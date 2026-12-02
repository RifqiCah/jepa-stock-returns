"""Split-safe sliding windows and cumulative-return targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


class ForecastWindowDataset:
    """Lazy NumPy dataset for one temporal split and context length."""

    def __init__(
        self,
        features: Any,
        close_prices: Any,
        asset_valid: Any,
        dates: pd.DatetimeIndex,
        split_indices: Mapping[str, int],
        split: str,
        context_length: int,
        max_horizon: int = 100,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if context_length <= 0 or max_horizon <= 0:
            raise ValueError("context_length and max_horizon must be positive.")
        if len(features.shape) != 3:
            raise ValueError("features must have shape [T, N, F].")
        if len(dates) != features.shape[0]:
            raise ValueError("Date count must match the feature tensor.")
        if close_prices.shape[:2] != features.shape[:2]:
            raise ValueError("Close prices must have shape [T, N].")
        if asset_valid.shape != features.shape[:2]:
            raise ValueError("asset_valid must have shape [T, N].")

        self.features = features
        self.close_prices = close_prices
        self.asset_valid = asset_valid
        self.dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
        if not self.dates.is_monotonic_increasing or self.dates.has_duplicates:
            raise ValueError("Dates must be strictly increasing and unique.")
        self.split = split
        self.context_length = context_length
        self.max_horizon = max_horizon

        start = int(split_indices["start_idx"])
        end = int(split_indices["end_idx"])
        if start < 0 or end > len(dates) or end <= start:
            raise ValueError(f"Invalid index range for {split}: [{start}, {end}).")
        first_origin = start + context_length - 1
        last_origin = end - max_horizon - 1
        if first_origin > last_origin:
            raise ValueError(
                f"Split {split} is too short for context={context_length} and "
                f"horizon={max_horizon}."
            )
        self.origins = np.arange(first_origin, last_origin + 1, dtype=np.int64)
        self.origins = np.asarray(
            [
                origin
                for origin in self.origins
                if self._has_valid_target(int(origin))
            ],
            dtype=np.int64,
        )
        if self.origins.size == 0:
            raise ValueError(f"No valid forecast origins found for split {split}.")

    def _has_valid_target(self, origin: int) -> bool:
        base = np.asarray(self.close_prices[origin], dtype=np.float64)
        future = np.asarray(
            self.close_prices[origin + 1 : origin + self.max_horizon + 1],
            dtype=np.float64,
        )
        valid = (
            np.isfinite(base)[None, :]
            & (base[None, :] > 0)
            & np.isfinite(future)
            & (future > 0)
        )
        return bool(valid.any())

    def __len__(self) -> int:
        return int(self.origins.size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        origin = int(self.origins[index])
        context_start = origin - self.context_length + 1
        x = np.asarray(
            self.features[context_start : origin + 1], dtype=np.float32
        )
        asset_mask = np.asarray(
            self.asset_valid[context_start : origin + 1], dtype=np.bool_
        )
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        base = np.asarray(self.close_prices[origin], dtype=np.float64)
        future = np.asarray(
            self.close_prices[origin + 1 : origin + self.max_horizon + 1],
            dtype=np.float64,
        )
        target_mask = (
            np.isfinite(base)[None, :]
            & (base[None, :] > 0)
            & np.isfinite(future)
            & (future > 0)
        ).T
        targets = np.zeros(
            (base.shape[0], self.max_horizon), dtype=np.float32
        )
        valid_targets = target_mask
        returns = np.log(future / base[None, :]).T
        targets[valid_targets] = returns[valid_targets].astype(np.float32)

        return {
            "features": x,
            "asset_mask": asset_mask,
            "targets": targets,
            "target_mask": target_mask,
            "base_close": base,
            "future_close": future.T,
            "origin_date": self.dates[origin].strftime("%Y-%m-%d"),
        }


def load_forecast_window_dataset(
    dataset_dir: str | Path,
    split: str,
    context_length: int,
    max_horizon: int = 100,
) -> ForecastWindowDataset:
    """Open processed Zarr arrays and construct one split-safe dataset."""
    import zarr

    dataset_dir = Path(dataset_dir)
    with (dataset_dir / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    split_key = {
        "train": "train",
        "validation": "val",
        "val": "val",
        "test": "test",
    }
    if split not in split_key:
        raise ValueError(f"Unknown split: {split}")
    split_config = manifest["splits"][split_key[split]]
    group = zarr.open_group(str(dataset_dir / "features.zarr"), mode="r")
    dates = pd.read_csv(dataset_dir / "dates.csv", parse_dates=["Date"])["Date"]
    return ForecastWindowDataset(
        group["X"],
        group["Close"],
        group["asset_valid"],
        pd.DatetimeIndex(dates),
        split_config,
        split_key[split],
        context_length,
        max_horizon,
    )
