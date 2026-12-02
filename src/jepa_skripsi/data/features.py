"""Causal OHLCV feature engineering for the 28-feature JEPA input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

FEATURE_NAMES = (
    "log_ret_1",
    "log_ret_5",
    "log_ret_21",
    "log_ret_63",
    "log_ret_126",
    "overnight_gap",
    "intraday_ret",
    "mom_126_21",
    "rvol_10",
    "rvol_21",
    "rvol_63",
    "rvol_ratio_10_63",
    "ewma_vol_hl10",
    "ewma_vol_hl20",
    "hl_log_range",
    "body_to_range",
    "upper_shadow",
    "lower_shadow",
    "log_volume",
    "log_dollar_volume",
    "rel_dvol_21",
    "dvol_z_21",
    "amihud_illiq_1",
    "amihud_illiq_21",
    "mkt_log_ret_1",
    "ret_vs_mkt_1",
    "mkt_rvol_21",
    "rel_vol",
)


@dataclass(frozen=True)
class FeaturePanel:
    """Panel ordered as trading dates × tickers × feature names."""

    dates: pd.DatetimeIndex
    tickers: tuple[str, ...]
    feature_names: tuple[str, ...]
    values: np.ndarray
    asset_valid: np.ndarray
    close_prices: np.ndarray


def _date_index(frame: pd.DataFrame) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.to_datetime(frame.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    index = index.normalize()
    if index.has_duplicates:
        raise ValueError("OHLCV input contains duplicate dates.")
    return index


def _log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    valid = (numerator > 0) & (denominator > 0)
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")
    result.loc[valid] = np.log(numerator.loc[valid] / denominator.loc[valid])
    return result


def _asset_features(frame: pd.DataFrame, epsilon: float) -> pd.DataFrame:
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(frame.columns):
        raise ValueError(f"OHLCV frame is missing columns: {sorted(required-set(frame.columns))}")

    bars = frame.loc[:, ["Open", "High", "Low", "Close", "Volume"]].apply(
        pd.to_numeric, errors="coerce"
    )
    valid_ohlc = (
        (bars[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
        & (bars["High"] >= bars["Low"])
        & (bars["Volume"] >= 0)
    )
    bars = bars.where(valid_ohlc, np.nan)

    open_price = bars["Open"]
    high = bars["High"]
    low = bars["Low"]
    close = bars["Close"]
    volume = bars["Volume"]
    log_ret_1 = _log_ratio(close, close.shift(1))
    returns = {
        f"log_ret_{window}": _log_ratio(close, close.shift(window))
        for window in (1, 5, 21, 63, 126)
    }

    realized_vol = {
        window: log_ret_1.rolling(window, min_periods=window).std(ddof=1)
        for window in (10, 21, 63)
    }
    dollar_volume = close * volume
    mean_dollar_volume = dollar_volume.rolling(21, min_periods=21).mean()
    std_dollar_volume = dollar_volume.rolling(21, min_periods=21).std(ddof=1)
    amihud_1 = log_ret_1.abs() / (dollar_volume + epsilon)
    half_life_alpha = {
        half_life: 1.0 - np.exp(-np.log(2.0) / half_life)
        for half_life in (10, 20)
    }

    features = pd.DataFrame(index=bars.index)
    features["log_ret_1"] = returns["log_ret_1"]
    for window in (5, 21, 63, 126):
        features[f"log_ret_{window}"] = returns[f"log_ret_{window}"]
    features["overnight_gap"] = _log_ratio(open_price, close.shift(1))
    features["intraday_ret"] = _log_ratio(close, open_price)
    features["mom_126_21"] = returns["log_ret_126"] - returns["log_ret_21"]
    for window in (10, 21, 63):
        features[f"rvol_{window}"] = realized_vol[window]
    features["rvol_ratio_10_63"] = realized_vol[10] / (
        realized_vol[63] + epsilon
    )
    for half_life, alpha in half_life_alpha.items():
        ewma_variance = log_ret_1.pow(2).ewm(
            alpha=alpha, adjust=False, min_periods=half_life
        ).mean()
        features[f"ewma_vol_hl{half_life}"] = np.sqrt(ewma_variance)
    features["hl_log_range"] = _log_ratio(high, low)
    log_range = features["hl_log_range"]
    features["body_to_range"] = _log_ratio(close, open_price).abs() / (
        log_range + epsilon
    )
    features["upper_shadow"] = _log_ratio(
        high, pd.concat([open_price, close], axis=1).max(axis=1)
    )
    features["lower_shadow"] = _log_ratio(
        pd.concat([open_price, close], axis=1).min(axis=1), low
    )
    features["log_volume"] = np.log1p(volume)
    features["log_dollar_volume"] = np.log1p(dollar_volume)
    features["rel_dvol_21"] = dollar_volume / (mean_dollar_volume + epsilon)
    features["dvol_z_21"] = (dollar_volume - mean_dollar_volume) / (
        std_dollar_volume + epsilon
    )
    features["amihud_illiq_1"] = amihud_1
    features["amihud_illiq_21"] = amihud_1.rolling(
        21, min_periods=21
    ).mean()
    return features


def build_feature_panel(
    bars_by_ticker: Mapping[str, pd.DataFrame],
    ticker_order: Sequence[str],
    *,
    epsilon: float = 1e-8,
) -> FeaturePanel:
    """Create all 28 features on the union of observed market dates.

    Assets with any missing feature on a date are invalid for that date. Their
    entire feature row remains NaN so the existing JEPA loader can mask it.
    """
    tickers = tuple(ticker_order)
    if not tickers:
        raise ValueError("At least one ticker is required.")
    missing_tickers = sorted(set(tickers) - set(bars_by_ticker))
    if missing_tickers:
        raise ValueError(f"Missing OHLCV frames for tickers: {missing_tickers}")

    normalized_frames: dict[str, pd.DataFrame] = {}
    all_dates: set[pd.Timestamp] = set()
    for ticker in tickers:
        frame = bars_by_ticker[ticker].copy()
        frame.index = _date_index(frame)
        normalized_frames[ticker] = frame
        all_dates.update(frame.index)
    dates = pd.DatetimeIndex(sorted(all_dates), name="Date")
    if len(dates) == 0:
        raise ValueError("No market dates found in OHLCV inputs.")

    per_asset = {
        ticker: _asset_features(
            normalized_frames[ticker].reindex(dates), epsilon=epsilon
        )
        for ticker in tickers
    }
    returns_matrix = pd.concat(
        {ticker: frame["log_ret_1"] for ticker, frame in per_asset.items()},
        axis=1,
    )
    rvol_matrix = pd.concat(
        {ticker: frame["rvol_21"] for ticker, frame in per_asset.items()},
        axis=1,
    )
    market_return = returns_matrix.mean(axis=1, skipna=True)
    market_rvol = rvol_matrix.mean(axis=1, skipna=True)

    values = np.full(
        (len(dates), len(tickers), len(FEATURE_NAMES)), np.nan, dtype=np.float64
    )
    close_prices = np.full((len(dates), len(tickers)), np.nan, dtype=np.float64)
    for asset_index, ticker in enumerate(tickers):
        aligned_bars = normalized_frames[ticker].reindex(dates)
        features = per_asset[ticker].copy()
        features["mkt_log_ret_1"] = market_return
        features["ret_vs_mkt_1"] = (
            features["log_ret_1"] - market_return
        )
        features["mkt_rvol_21"] = market_rvol
        features["rel_vol"] = features["rvol_21"] / (market_rvol + epsilon)
        features = features.loc[:, FEATURE_NAMES]
        asset_values = features.to_numpy(dtype=np.float64)
        valid = np.isfinite(asset_values).all(axis=1)
        asset_values[~valid, :] = np.nan
        values[:, asset_index, :] = asset_values
        closes = pd.to_numeric(aligned_bars["Close"], errors="coerce").to_numpy(
            dtype=np.float64, copy=True
        )
        closes[~np.isfinite(closes) | (closes <= 0)] = np.nan
        close_prices[:, asset_index] = closes

    asset_valid = np.isfinite(values).all(axis=-1)
    return FeaturePanel(
        dates=dates,
        tickers=tickers,
        feature_names=FEATURE_NAMES,
        values=values,
        asset_valid=asset_valid,
        close_prices=close_prices,
    )
