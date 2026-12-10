"""Full-market panel features and masked multi-output helpers for XGBoost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PanelReturnSplit:
    features: np.ndarray
    targets: np.ndarray
    target_mask: np.ndarray
    base_close: np.ndarray
    future_close: np.ndarray
    origin_dates: np.ndarray
    origin_count: int
    ticker_count: int
    horizon_count: int


def build_panel_return_matrix(
    dataset: Any, *, ticker_count: int
) -> PanelReturnSplit:
    """Flatten each full-market context while preserving all target masks."""
    if ticker_count <= 0 or len(dataset) <= 0:
        raise ValueError("ticker_count and dataset length must be positive.")

    first_sample = dataset[0]
    context_length, sample_ticker_count, feature_count = np.asarray(
        first_sample["features"]
    ).shape
    if sample_ticker_count != ticker_count:
        raise ValueError("Feature asset count must match the ticker list.")
    horizon_count = np.asarray(first_sample["targets"]).shape[-1]
    origin_count = len(dataset)
    feature_width = context_length * ticker_count * feature_count
    feature_width += context_length * ticker_count

    features = np.empty((origin_count, feature_width), dtype=np.float32)
    targets = np.empty(
        (origin_count, ticker_count, horizon_count), dtype=np.float32
    )
    target_mask = np.empty(
        (origin_count, ticker_count, horizon_count), dtype=bool
    )
    base_close = np.empty((origin_count, ticker_count), dtype=np.float64)
    future_close = np.empty(
        (origin_count, ticker_count, horizon_count), dtype=np.float64
    )
    origin_dates: list[str] = []

    for origin_index in range(origin_count):
        sample = dataset[origin_index]
        context_features = np.asarray(sample["features"], dtype=np.float32)
        asset_mask = np.asarray(sample["asset_mask"], dtype=bool)
        sample_targets = np.asarray(sample["targets"], dtype=np.float32)
        sample_target_mask = np.asarray(sample["target_mask"], dtype=bool)
        if context_features.shape != (
            context_length,
            ticker_count,
            feature_count,
        ):
            raise ValueError("Feature shape changed within the forecast dataset.")
        if asset_mask.shape != (context_length, ticker_count):
            raise ValueError("Asset mask must match context and ticker dimensions.")
        if sample_targets.shape != (ticker_count, horizon_count):
            raise ValueError("Targets must have shape [tickers, horizons].")
        if sample_target_mask.shape != sample_targets.shape:
            raise ValueError("Target mask must match the target shape.")

        features[origin_index] = np.concatenate(
            (context_features.reshape(-1), asset_mask.reshape(-1).astype(np.float32))
        )
        targets[origin_index] = sample_targets
        target_mask[origin_index] = sample_target_mask
        base_close[origin_index] = np.asarray(
            sample["base_close"], dtype=np.float64
        )
        future_close[origin_index] = np.asarray(
            sample["future_close"], dtype=np.float64
        )
        origin_dates.append(str(sample["origin_date"]))

    if not np.isfinite(features).all():
        raise ValueError("XGBoost panel features contain non-finite values.")
    if np.any(target_mask & ~np.isfinite(targets)):
        raise ValueError("A valid cumulative-return target is non-finite.")
    return PanelReturnSplit(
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


def masked_squared_error_gradients(
    prediction: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return squared-error gradients with zero contribution for masked labels."""
    if prediction.shape != target.shape or target_mask.shape != target.shape:
        raise ValueError("Prediction, target, and target_mask shapes must match.")
    if not np.isfinite(prediction).all():
        raise ValueError("XGBoost produced non-finite predictions.")
    mask = np.asarray(target_mask, dtype=bool)
    gradient = np.zeros_like(prediction)
    gradient[mask] = prediction[mask] - target[mask]
    hessian = mask.astype(prediction.dtype, copy=False)
    return gradient, hessian


def masked_rmse(
    prediction: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
) -> float:
    """Compute RMSE over only valid labels in a multi-output target matrix."""
    if prediction.shape != target.shape or target_mask.shape != target.shape:
        raise ValueError("Prediction, target, and target_mask shapes must match.")
    valid = np.asarray(target_mask, dtype=bool)
    if not valid.any():
        raise ValueError("Masked RMSE requires at least one valid target.")
    errors = prediction[valid] - target[valid]
    if not np.isfinite(errors).all():
        raise ValueError("Masked RMSE received non-finite errors.")
    return float(np.sqrt(np.square(errors).mean()))
