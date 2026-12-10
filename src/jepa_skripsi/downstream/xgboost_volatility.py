"""Tabular XGBoost input preparation for the 21-day volatility task."""

from __future__ import annotations

from typing import Any

import numpy as np


def _sample_features(
    sample: dict[str, Any],
    valid_assets: np.ndarray,
    ticker_count: int,
) -> np.ndarray:
    features = np.asarray(sample["features"], dtype=np.float32)
    asset_mask = np.asarray(sample["asset_mask"], dtype=np.float32)
    if features.ndim != 3 or asset_mask.shape != features.shape[:2]:
        raise ValueError("Expected features [context, assets, features] and matching mask.")
    if features.shape[1] != ticker_count:
        raise ValueError("Feature asset count must match the ticker list.")
    if valid_assets.shape != (ticker_count,):
        raise ValueError("Valid-asset mask must match the ticker list.")

    features_by_asset = features.transpose(1, 0, 2).reshape(ticker_count, -1)
    masks_by_asset = asset_mask.T
    ticker_one_hot = np.eye(ticker_count, dtype=np.float32)
    return np.concatenate(
        (
            features_by_asset[valid_assets],
            masks_by_asset[valid_assets],
            ticker_one_hot[valid_assets],
        ),
        axis=1,
    )


def build_training_matrix(
    dataset: Any,
    *,
    ticker_count: int,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten each valid ticker-origin context into one supervised row."""
    if ticker_count <= 0 or epsilon <= 0:
        raise ValueError("ticker_count and epsilon must be positive.")
    valid_count = sum(
        int(np.asarray(dataset[index]["target_mask"], dtype=bool).sum())
        for index in range(len(dataset))
    )
    if valid_count == 0:
        raise ValueError("No valid target rows are available for XGBoost.")

    first_sample = dataset[0]
    context_length, _, feature_count = np.asarray(first_sample["features"]).shape
    feature_width = context_length * feature_count + context_length + ticker_count
    matrix = np.empty((valid_count, feature_width), dtype=np.float32)
    targets = np.empty(valid_count, dtype=np.float32)
    cursor = 0
    for index in range(len(dataset)):
        sample = dataset[index]
        valid_assets = np.asarray(sample["target_mask"], dtype=bool)[:, 0]
        row_features = _sample_features(sample, valid_assets, ticker_count)
        row_targets = np.asarray(sample["raw_targets"], dtype=np.float32)[:, 0]
        count = int(valid_assets.sum())
        matrix[cursor : cursor + count] = row_features
        targets[cursor : cursor + count] = np.log(
            row_targets[valid_assets] + epsilon
        )
        cursor += count
    if cursor != valid_count:
        raise RuntimeError("XGBoost feature/target row count changed during extraction.")
    return matrix, targets


def collect_dataset_predictions(
    model: Any,
    dataset: Any,
    *,
    ticker_count: int,
    epsilon: float,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Predict in origin batches and retain the JEPA volatility artifact shape."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    origin_count = len(dataset)
    predictions = np.zeros((origin_count, ticker_count, 1), dtype=np.float32)
    targets = np.zeros_like(predictions)
    masks = np.zeros_like(predictions, dtype=bool)
    baselines = np.zeros_like(predictions)
    dates: list[str] = []

    for batch_start in range(0, origin_count, batch_size):
        batch_end = min(batch_start + batch_size, origin_count)
        feature_rows: list[np.ndarray] = []
        batch_indices: list[tuple[int, np.ndarray, int]] = []
        for index in range(batch_start, batch_end):
            sample = dataset[index]
            valid_assets = np.asarray(sample["target_mask"], dtype=bool)[:, 0]
            feature_rows.append(
                _sample_features(sample, valid_assets, ticker_count)
            )
            batch_indices.append((index, valid_assets, int(valid_assets.sum())))
            targets[index] = np.asarray(sample["raw_targets"], dtype=np.float32)
            masks[index] = np.asarray(sample["target_mask"], dtype=bool)
            baselines[index] = np.asarray(
                sample["baseline_predictions"], dtype=np.float32
            )
            dates.append(str(sample["origin_date"]))

        predicted_log_volatility = model.predict(np.concatenate(feature_rows))
        cursor = 0
        for index, valid_assets, count in batch_indices:
            batch_predictions = predicted_log_volatility[cursor : cursor + count]
            raw_predictions = np.maximum(
                np.exp(np.clip(batch_predictions, -50.0, 50.0)) - epsilon,
                0.0,
            )
            predictions[index, valid_assets, 0] = raw_predictions
            cursor += count

    return {
        "predictions": predictions,
        "targets": targets,
        "target_mask": masks,
        "baseline_predictions": baselines,
        "origin_dates": np.asarray(dates, dtype=str),
    }
