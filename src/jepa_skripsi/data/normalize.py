"""Two-stage cross-sectional and train-only temporal normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_feature_tensor(
    values: np.ndarray,
    dates: pd.DatetimeIndex,
    train_start: str,
    train_end: str,
    *,
    epsilon: float = 1e-8,
    mad_scale_factor: float = 1.0,
    mad_zero_fallback: float = 1.0,
) -> tuple[np.ndarray, dict[str, list[float] | str | float]]:
    """Robust-scale each date across assets, then z-score using train only."""
    if values.ndim != 3:
        raise ValueError("Feature tensor must have shape [T, N, F].")
    if len(dates) != values.shape[0]:
        raise ValueError("Date count must match the tensor time dimension.")
    if mad_scale_factor <= 0 or mad_zero_fallback <= 0 or epsilon <= 0:
        raise ValueError("Normalization scales and epsilon must be positive.")

    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    train_mask = (dates >= pd.Timestamp(train_start)) & (
        dates <= pd.Timestamp(train_end)
    )
    if not train_mask.any():
        raise ValueError("No observations fall within the training period.")

    robust = np.full(values.shape, np.nan, dtype=np.float64)
    medians = np.full((values.shape[0], values.shape[2]), np.nan)
    mads = np.full_like(medians, np.nan)
    for time_index in range(values.shape[0]):
        for feature_index in range(values.shape[2]):
            column = values[time_index, :, feature_index]
            valid = np.isfinite(column)
            if not valid.any():
                continue
            median = float(np.median(column[valid]))
            mad = float(np.median(np.abs(column[valid] - median)))
            scale = mad * mad_scale_factor
            if scale <= epsilon:
                scale = mad_zero_fallback
            robust[time_index, valid, feature_index] = (
                column[valid] - median
            ) / scale
            medians[time_index, feature_index] = median
            mads[time_index, feature_index] = mad

    training_values = robust[train_mask]
    means = np.empty(values.shape[2], dtype=np.float64)
    stds = np.empty_like(means)
    for feature_index in range(values.shape[2]):
        column = training_values[:, :, feature_index]
        valid = np.isfinite(column)
        if not valid.any():
            raise ValueError(
                f"Feature index {feature_index} has no valid train observations."
            )
        means[feature_index] = float(column[valid].mean())
        std = float(column[valid].std(ddof=0))
        stds[feature_index] = std if std > epsilon else 1.0

    normalized = (robust - means[None, None, :]) / stds[None, None, :]
    stats: dict[str, list[float] | str | float] = {
        "method": "cross_sectional_median_mad_then_train_zscore",
        "train_start": pd.Timestamp(train_start).date().isoformat(),
        "train_end": pd.Timestamp(train_end).date().isoformat(),
        "mad_scale_factor": float(mad_scale_factor),
        "mad_zero_fallback": float(mad_zero_fallback),
        "epsilon": float(epsilon),
        "temporal_ddof": 0.0,
        "temporal_mean": means.tolist(),
        "temporal_std": stds.tolist(),
        "cross_sectional_dates": dates.strftime("%Y-%m-%d").tolist(),
        "cross_sectional_median": medians.tolist(),
        "cross_sectional_mad": mads.tolist(),
    }
    return normalized, stats
