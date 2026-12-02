"""Split-safe evaluation and volatility-stratified metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader

from .model import MarketForecaster


def training_volatility_groups(dataset_dir: str | Path) -> np.ndarray:
    """Assign assets to volatility tertiles using training data only."""
    dataset_dir = Path(dataset_dir)
    with (dataset_dir / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    train = manifest["splits"]["train"]
    group = zarr.open_group(str(dataset_dir / "features.zarr"), mode="r")
    start = int(train["start_idx"])
    end = int(train["end_idx"])
    close = np.asarray(group["Close"][start:end], dtype=np.float64)
    valid = np.asarray(group["asset_valid"][start:end], dtype=bool)
    if close.shape != valid.shape or close.ndim != 2:
        raise ValueError("Close and asset_valid must have matching [T,N] shapes.")

    previous = close[:-1]
    current = close[1:]
    pair_valid = (
        valid[:-1]
        & valid[1:]
        & np.isfinite(previous)
        & np.isfinite(current)
        & (previous > 0)
        & (current > 0)
    )
    returns = np.zeros_like(current)
    returns[pair_valid] = np.log(current[pair_valid] / previous[pair_valid])
    volatility = np.full(close.shape[1], np.nan, dtype=np.float64)
    for asset_index in range(close.shape[1]):
        samples = returns[pair_valid[:, asset_index], asset_index]
        if samples.size >= 2:
            volatility[asset_index] = np.std(samples, ddof=1)

    labels = np.full(close.shape[1], "unknown", dtype=object)
    known_assets = np.flatnonzero(np.isfinite(volatility))
    ordered = known_assets[np.argsort(volatility[known_assets], kind="stable")]
    for name, indices in zip(
        ("low_vol", "medium_vol", "high_vol"), np.array_split(ordered, 3)
    ):
        labels[indices] = name
    return labels


def collect_predictions(
    model: MarketForecaster | None,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Collect masked targets and predictions for one evaluation split."""
    target_batches = []
    mask_batches = []
    prediction_batches = []
    dates: list[str] = []
    if model is not None:
        model.eval()

    with torch.no_grad():
        for batch in loader:
            targets = batch["targets"].to(device, non_blocking=True)
            target_mask = batch["target_mask"].to(device, non_blocking=True)
            if model is None:
                prediction = torch.zeros_like(targets)
            else:
                features = batch["features"].to(device, non_blocking=True)
                asset_mask = batch["asset_mask"].to(device, non_blocking=True)
                prediction = model(features, asset_mask)
            prediction_batches.append(prediction.cpu().numpy())
            target_batches.append(targets.cpu().numpy())
            mask_batches.append(target_mask.cpu().numpy().astype(bool))
            dates.extend(str(date) for date in batch["origin_date"])

    if not target_batches:
        raise ValueError("Evaluation loader produced no samples.")
    return {
        "predictions": np.concatenate(prediction_batches, axis=0),
        "targets": np.concatenate(target_batches, axis=0),
        "target_mask": np.concatenate(mask_batches, axis=0),
        "origin_dates": np.asarray(dates, dtype=str),
    }


def calculate_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    target_mask: np.ndarray,
    *,
    volatility_groups: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Calculate MAE/RMSE for each horizon and optional asset group."""
    if targets.shape != predictions.shape or target_mask.shape != targets.shape:
        raise ValueError("Targets, predictions, and masks must have matching shapes.")
    if targets.ndim != 3:
        raise ValueError("Forecast arrays must have shape [samples, assets, horizons].")

    asset_count = targets.shape[1]
    groups: list[tuple[str, np.ndarray]] = [
        ("all", np.arange(asset_count, dtype=np.int64))
    ]
    if volatility_groups is not None:
        if volatility_groups.shape != (asset_count,):
            raise ValueError("volatility_groups must have one label per asset.")
        for name in ("low_vol", "medium_vol", "high_vol", "unknown"):
            indices = np.flatnonzero(volatility_groups == name)
            if indices.size:
                groups.append((name, indices))

    rows = []
    for group_name, asset_indices in groups:
        y_true = targets[:, asset_indices, :]
        y_pred = predictions[:, asset_indices, :]
        mask = target_mask[:, asset_indices, :]
        for horizon_index in range(targets.shape[2]):
            valid = mask[:, :, horizon_index]
            count = int(valid.sum())
            if count:
                error = y_pred[:, :, horizon_index][valid] - y_true[
                    :, :, horizon_index
                ][valid]
                mae = float(np.abs(error).mean())
                rmse = float(np.sqrt(np.square(error).mean()))
            else:
                mae = float("nan")
                rmse = float("nan")
            rows.append(
                {
                    "group": group_name,
                    "horizon": horizon_index + 1,
                    "n_valid": count,
                    "mae": mae,
                    "rmse": rmse,
                }
            )
    return rows


def save_predictions(
    path: str | Path,
    predictions: dict[str, Any],
    tickers: list[str],
) -> None:
    np.savez_compressed(
        path,
        predictions=predictions["predictions"],
        targets=predictions["targets"],
        target_mask=predictions["target_mask"],
        origin_dates=predictions["origin_dates"],
        tickers=np.asarray(tickers, dtype=str),
    )
