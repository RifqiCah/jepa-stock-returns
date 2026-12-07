"""Split-safe downstream datasets and evaluation for realized volatility."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import zarr
from torch.utils.data import DataLoader

from .model import MarketForecaster


class VolatilityWindowDataset:
    """Build future realized-volatility targets and persistence forecasts."""

    def __init__(
        self,
        features: Any,
        close_prices: Any,
        asset_valid: Any,
        dates: pd.DatetimeIndex,
        split_indices: Mapping[str, int],
        split: str,
        context_length: int,
        volatility_window: int = 21,
        epsilon: float = 1e-8,
    ) -> None:
        if split not in {"train", "validation", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if context_length <= 0 or volatility_window < 2 or epsilon <= 0:
            raise ValueError(
                "Context and epsilon must be positive; volatility_window "
                "must be at least 2."
            )
        if len(features.shape) != 3:
            raise ValueError("features must have shape [T, N, F].")
        if len(dates) != features.shape[0]:
            raise ValueError("Date count must match the feature tensor.")
        if close_prices.shape != features.shape[:2]:
            raise ValueError("close_prices must have shape [T, N].")
        if asset_valid.shape != features.shape[:2]:
            raise ValueError("asset_valid must have shape [T, N].")

        self.features = features
        self.close_prices = close_prices
        self.asset_valid = asset_valid
        self.dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
        if not self.dates.is_monotonic_increasing or self.dates.has_duplicates:
            raise ValueError("Dates must be strictly increasing and unique.")
        self.split = "validation" if split == "val" else split
        self.context_length = context_length
        self.volatility_window = volatility_window
        self.epsilon = epsilon

        start = int(split_indices["start_idx"])
        end = int(split_indices["end_idx"])
        if start < 0 or end > len(dates) or end <= start:
            raise ValueError(f"Invalid index range for {split}: [{start}, {end}).")

        # Both the historical baseline and future label require 21 complete
        # one-day returns; all their closes must remain in this split.
        first_origin = start + max(context_length - 1, volatility_window)
        last_origin = end - volatility_window - 1
        if first_origin > last_origin:
            raise ValueError(
                f"Split {split} is too short for context={context_length} and "
                f"volatility_window={volatility_window}."
            )
        self.origins = np.asarray(
            [
                origin
                for origin in range(first_origin, last_origin + 1)
                if self._has_valid_target(origin)
            ],
            dtype=np.int64,
        )
        if self.origins.size == 0:
            raise ValueError(f"No valid volatility origins found for split {split}.")

    def _returns_and_mask(
        self, start: int, end: int
    ) -> tuple[np.ndarray, np.ndarray]:
        closes = np.asarray(self.close_prices[start:end], dtype=np.float64)
        pair_valid = (
            np.isfinite(closes[:-1])
            & np.isfinite(closes[1:])
            & (closes[:-1] > 0)
            & (closes[1:] > 0)
        )
        returns = np.zeros((closes.shape[0] - 1, closes.shape[1]), dtype=np.float64)
        returns[pair_valid] = np.log(closes[1:][pair_valid] / closes[:-1][pair_valid])
        return returns, pair_valid

    def _volatility_data(
        self, origin: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        window = self.volatility_window
        past_returns, past_valid = self._returns_and_mask(
            origin - window, origin + 1
        )
        future_returns, future_valid = self._returns_and_mask(
            origin, origin + window + 1
        )
        valid = past_valid.all(axis=0) & future_valid.all(axis=0)
        historical_volatility = np.zeros(past_returns.shape[1], dtype=np.float64)
        future_volatility = np.zeros_like(historical_volatility)
        historical_volatility[valid] = np.std(
            past_returns[:, valid], axis=0, ddof=1
        )
        future_volatility[valid] = np.std(future_returns[:, valid], axis=0, ddof=1)
        return future_volatility, historical_volatility, valid

    def _has_valid_target(self, origin: int) -> bool:
        _, _, valid = self._volatility_data(origin)
        return bool(valid.any())

    def __len__(self) -> int:
        return int(self.origins.size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        origin = int(self.origins[index])
        context_start = origin - self.context_length + 1
        features = np.asarray(
            self.features[context_start : origin + 1], dtype=np.float32
        )
        asset_mask = np.asarray(
            self.asset_valid[context_start : origin + 1], dtype=np.bool_
        )
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        future_volatility, historical_volatility, target_mask = (
            self._volatility_data(origin)
        )
        log_targets = np.zeros_like(future_volatility, dtype=np.float32)
        log_targets[target_mask] = np.log(
            future_volatility[target_mask] + self.epsilon
        ).astype(np.float32)
        return {
            "features": features,
            "asset_mask": asset_mask,
            "targets": log_targets[:, None],
            "raw_targets": future_volatility.astype(np.float32)[:, None],
            "baseline_predictions": historical_volatility.astype(np.float32)[:, None],
            "target_mask": target_mask[:, None],
            "origin_date": self.dates[origin].strftime("%Y-%m-%d"),
        }


def load_volatility_window_dataset(
    dataset_dir: str | Path,
    split: str,
    context_length: int,
    volatility_window: int = 21,
    epsilon: float = 1e-8,
) -> VolatilityWindowDataset:
    """Open processed Zarr arrays and construct one split-safe dataset."""
    dataset_dir = Path(dataset_dir)
    with (dataset_dir / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    split_key = {"train": "train", "validation": "val", "val": "val", "test": "test"}
    if split not in split_key:
        raise ValueError(f"Unknown split: {split}")
    group = zarr.open_group(str(dataset_dir / "features.zarr"), mode="r")
    dates = pd.read_csv(dataset_dir / "dates.csv", parse_dates=["Date"])["Date"]
    return VolatilityWindowDataset(
        group["X"],
        group["Close"],
        group["asset_valid"],
        pd.DatetimeIndex(dates),
        manifest["splits"][split_key[split]],
        split_key[split],
        context_length,
        volatility_window,
        epsilon,
    )


def collect_volatility_predictions(
    model: MarketForecaster | None,
    loader: DataLoader,
    device: torch.device,
    *,
    epsilon: float,
) -> dict[str, np.ndarray]:
    """Collect raw-scale JEPA/persistence forecasts for one split."""
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    baseline_predictions: list[np.ndarray] = []
    dates: list[str] = []
    if model is not None:
        model.eval()

    with torch.no_grad():
        for batch in loader:
            target_mask = batch["target_mask"].to(device, non_blocking=True)
            if model is None:
                prediction = batch["baseline_predictions"].to(
                    device, non_blocking=True
                )
            else:
                features = batch["features"].to(device, non_blocking=True)
                asset_mask = batch["asset_mask"].to(device, non_blocking=True)
                log_prediction = model(features, asset_mask)
                prediction = torch.exp(log_prediction) - epsilon
                prediction = prediction.clamp_min(0.0)
            predictions.append(prediction.cpu().numpy())
            targets.append(batch["raw_targets"].numpy())
            masks.append(target_mask.cpu().numpy().astype(bool))
            baseline_predictions.append(batch["baseline_predictions"].numpy())
            dates.extend(str(date) for date in batch["origin_date"])

    if not targets:
        raise ValueError("Evaluation loader produced no samples.")
    collected_predictions = np.concatenate(predictions, axis=0)
    collected_targets = np.concatenate(targets, axis=0)
    collected_masks = np.concatenate(masks, axis=0)
    collected_baselines = np.concatenate(baseline_predictions, axis=0)
    if not (
        np.isfinite(collected_predictions[collected_masks]).all()
        and np.isfinite(collected_targets[collected_masks]).all()
        and np.isfinite(collected_baselines[collected_masks]).all()
    ):
        raise ValueError("A valid volatility forecast contains non-finite values.")
    return {
        "predictions": collected_predictions,
        "targets": collected_targets,
        "target_mask": collected_masks,
        "baseline_predictions": collected_baselines,
        "origin_dates": np.asarray(dates, dtype=str),
    }


def calculate_volatility_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    target_mask: np.ndarray,
) -> dict[str, float | int]:
    """Calculate MAE/RMSE over valid origin-asset volatility forecasts."""
    if targets.shape != predictions.shape or target_mask.shape != targets.shape:
        raise ValueError("Targets, predictions, and masks must have matching shapes.")
    if targets.ndim != 3 or targets.shape[-1] != 1:
        raise ValueError("Volatility arrays must have shape [samples, assets, 1].")
    valid = np.asarray(target_mask, dtype=bool)
    count = int(valid.sum())
    if count == 0:
        raise ValueError("No valid volatility targets are available for evaluation.")
    error = predictions[valid].astype(np.float64) - targets[valid].astype(np.float64)
    return {
        "n_valid": count,
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
    }


def save_volatility_predictions(
    path: str | Path,
    predictions: dict[str, np.ndarray],
    tickers: list[str],
    *,
    volatility_window: int = 21,
) -> None:
    np.savez_compressed(
        path,
        predictions=predictions["predictions"],
        targets=predictions["targets"],
        target_mask=predictions["target_mask"],
        baseline_predictions=predictions["baseline_predictions"],
        origin_dates=predictions["origin_dates"],
        tickers=np.asarray(tickers, dtype=str),
        target_name=np.asarray("forward_realized_volatility_21"),
        volatility_window=np.asarray(volatility_window),
        annualized=np.asarray(False),
    )
