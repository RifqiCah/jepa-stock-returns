"""Tabular feature construction and prediction helpers for return XGBoost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ReturnTabularSplit:
    features: np.ndarray
    targets: np.ndarray
    target_mask: np.ndarray
    base_close: np.ndarray
    future_close: np.ndarray
    origin_dates: np.ndarray
    origin_count: int
    ticker_count: int
    horizon_count: int


def build_return_matrix(dataset: Any, *, ticker_count: int) -> ReturnTabularSplit:
    """Flatten each origin/ticker context while preserving all horizon labels."""
    if ticker_count <= 0 or len(dataset) <= 0:
        raise ValueError("ticker_count and dataset length must be positive.")

    first_sample = dataset[0]
    context_length, sample_ticker_count, feature_count = np.asarray(
        first_sample["features"]
    ).shape
    if sample_ticker_count != ticker_count:
        raise ValueError("Feature asset count must match the ticker list.")
    horizon_count = np.asarray(first_sample["targets"]).shape[-1]
    feature_width = context_length * feature_count + context_length + ticker_count
    origin_count = len(dataset)
    row_count = origin_count * ticker_count

    features = np.empty((row_count, feature_width), dtype=np.float32)
    targets = np.empty((row_count, horizon_count), dtype=np.float32)
    target_mask = np.empty((row_count, horizon_count), dtype=bool)
    base_close = np.empty((origin_count, ticker_count), dtype=np.float64)
    future_close = np.empty(
        (origin_count, ticker_count, horizon_count), dtype=np.float64
    )
    origin_dates: list[str] = []
    ticker_one_hot = np.eye(ticker_count, dtype=np.float32)

    for origin_index in range(origin_count):
        sample = dataset[origin_index]
        context_features = np.asarray(sample["features"], dtype=np.float32)
        asset_mask = np.asarray(sample["asset_mask"], dtype=bool)
        sample_targets = np.asarray(sample["targets"], dtype=np.float32)
        sample_target_mask = np.asarray(sample["target_mask"], dtype=bool)
        if context_features.shape != (context_length, ticker_count, feature_count):
            raise ValueError("Feature shape changed within the forecast dataset.")
        if asset_mask.shape != (context_length, ticker_count):
            raise ValueError("Asset mask must match the context and ticker dimensions.")
        if sample_targets.shape != (ticker_count, horizon_count):
            raise ValueError("Targets must have shape [tickers, horizons].")
        if sample_target_mask.shape != sample_targets.shape:
            raise ValueError("Target mask must match the target shape.")

        start = origin_index * ticker_count
        end = start + ticker_count
        features_by_ticker = context_features.transpose(1, 0, 2).reshape(
            ticker_count, context_length * feature_count
        )
        masks_by_ticker = asset_mask.T.astype(np.float32, copy=False)
        features[start:end] = np.concatenate(
            (features_by_ticker, masks_by_ticker, ticker_one_hot), axis=1
        )
        targets[start:end] = sample_targets
        target_mask[start:end] = sample_target_mask
        base_close[origin_index] = np.asarray(
            sample["base_close"], dtype=np.float64
        )
        future_close[origin_index] = np.asarray(
            sample["future_close"], dtype=np.float64
        )
        origin_dates.append(str(sample["origin_date"]))

    if not np.isfinite(features).all():
        raise ValueError("XGBoost input features contain non-finite values.")
    if np.any(target_mask & ~np.isfinite(targets)):
        raise ValueError("A valid cumulative-return target is non-finite.")
    return ReturnTabularSplit(
        features=features,
        targets=targets,
        target_mask=target_mask,
        base_close=base_close,
        future_close=future_close,
        origin_dates=np.asarray(origin_dates, dtype=str),
        origin_count=origin_count,
        ticker_count=ticker_count,
        horizon_count=horizon_count,
    )


def predict_return_horizon(
    model: Any,
    dataset: ReturnTabularSplit,
    *,
    horizon_index: int,
    xgboost_module: Any,
) -> np.ndarray:
    """Predict one horizon for valid ticker-origin rows and restore panel shape."""
    if not 0 <= horizon_index < dataset.horizon_count:
        raise ValueError("horizon_index is outside the configured target range.")
    valid = dataset.target_mask[:, horizon_index]
    if not valid.any():
        raise ValueError(f"Horizon {horizon_index + 1} has no valid targets.")

    matrix = xgboost_module.DMatrix(dataset.features[valid])
    predictions = np.asarray(
        model.predict(
            matrix, iteration_range=(0, int(model.best_iteration) + 1)
        ),
        dtype=np.float32,
    )
    if predictions.shape != (int(valid.sum()),) or not np.isfinite(predictions).all():
        raise ValueError("XGBoost returned invalid horizon predictions.")

    flattened = np.zeros(dataset.origin_count * dataset.ticker_count, dtype=np.float32)
    flattened[valid] = predictions
    return flattened.reshape(dataset.origin_count, dataset.ticker_count)


def pooled_rmse(squared_error_sum: float, valid_count: int) -> float:
    """Compute RMSE from summed squared errors across multiple horizons."""
    if (
        valid_count <= 0
        or not np.isfinite(squared_error_sum)
        or squared_error_sum < 0
    ):
        raise ValueError("Pooled RMSE requires finite nonnegative error and rows.")
    return float(np.sqrt(squared_error_sum / valid_count))
