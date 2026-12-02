"""Write model-ready feature tensors and split manifests."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .features import FeaturePanel
from .normalize import normalize_feature_tensor


def _split_indices(
    dates: pd.DatetimeIndex, split_config: Mapping[str, Mapping[str, str]]
) -> dict[str, dict[str, Any]]:
    splits: dict[str, dict[str, Any]] = {}
    previous_end = 0
    for config_name, manifest_name in (
        ("train", "train"),
        ("validation", "val"),
        ("test", "test"),
    ):
        config = split_config[config_name]
        mask = (dates >= pd.Timestamp(config["start"])) & (
            dates <= pd.Timestamp(config["end"])
        )
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            raise ValueError(
                f"No feature dates found for the {config_name} split."
            )
        if indices[0] != previous_end:
            raise ValueError(
                f"Split {config_name} is not contiguous with the preceding split."
            )
        if not mask[indices[0] : indices[-1] + 1].all():
            raise ValueError(
                f"Split {config_name} has non-contiguous date indices."
            )
        splits[manifest_name] = {
            "start_idx": int(indices[0]),
            "end_idx": int(indices[-1] + 1),
            "n_days": int(indices.size),
            "start_date": dates[indices[0]].date().isoformat(),
            "end_date": dates[indices[-1]].date().isoformat(),
        }
        previous_end = int(indices[-1] + 1)
    if previous_end != len(dates):
        raise ValueError(
            "Some dataset dates are outside the configured train/validation/test splits."
        )
    return splits


def prepare_processed_arrays(
    panel: FeaturePanel,
    split_config: Mapping[str, Mapping[str, str]],
    *,
    epsilon: float = 1e-8,
    mad_scale_factor: float = 1.0,
    mad_zero_fallback: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, dict[str, Any]]:
    """Normalize a panel and build the manifest consumed by the JEPA loader."""
    model_start = pd.Timestamp(split_config["train"]["start"])
    model_end = pd.Timestamp(split_config["test"]["end"])
    in_model_period = (panel.dates >= model_start) & (panel.dates <= model_end)
    if not in_model_period.any():
        raise ValueError("No feature dates fall within the configured model period.")

    dates = panel.dates[in_model_period]
    values = panel.values[in_model_period]
    asset_valid = panel.asset_valid[in_model_period]
    close_prices = panel.close_prices[in_model_period]
    keep_dates = asset_valid.any(axis=1)
    dates = dates[keep_dates]
    values = values[keep_dates]
    asset_valid = asset_valid[keep_dates]
    close_prices = close_prices[keep_dates]
    if not len(dates):
        raise ValueError("No dates contain a valid asset feature vector.")

    train = split_config["train"]
    normalized, stats = normalize_feature_tensor(
        values,
        dates,
        train["start"],
        train["end"],
        epsilon=epsilon,
        mad_scale_factor=mad_scale_factor,
        mad_zero_fallback=mad_zero_fallback,
    )
    splits = _split_indices(dates, split_config)
    manifest = {
        "total_days": int(len(dates)),
        "n_assets": len(panel.tickers),
        "n_features": len(panel.feature_names),
        "feature_names": list(panel.feature_names),
        "date_start": dates[0].date().isoformat(),
        "date_end": dates[-1].date().isoformat(),
        "splits": splits,
    }
    return (
        normalized.astype(np.float32),
        asset_valid,
        close_prices.astype(np.float32),
        dates,
        {"manifest": manifest, "normalization": stats},
    )


def _zarr_group(path: Path) -> Any:
    zarr = import_module("zarr")
    major_version = int(zarr.__version__.split(".", maxsplit=1)[0])
    if major_version >= 3:
        return zarr.open_group(str(path), mode="w", zarr_format=2)
    return zarr.open_group(str(path), mode="w")


def _create_array(
    group: Any, name: str, data: np.ndarray, chunks: tuple[int, ...], zarr_major: int
) -> None:
    if zarr_major >= 3:
        group.create_array(name, data=data, chunks=chunks, overwrite=True)
    else:
        group.create_dataset(
            name,
            data=data,
            shape=data.shape,
            dtype=data.dtype,
            chunks=chunks,
            overwrite=True,
        )


def write_processed_dataset(
    output_dir: str | Path,
    values: np.ndarray,
    asset_valid: np.ndarray,
    close_prices: np.ndarray,
    dates: pd.DatetimeIndex,
    tickers: Sequence[str],
    feature_names: Sequence[str],
    metadata: Mapping[str, Any],
) -> Path:
    """Write Zarr v2 arrays plus metadata files required for reproducibility."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    zarr_path = output_dir / "features.zarr"
    zarr = import_module("zarr")
    major_version = int(zarr.__version__.split(".", maxsplit=1)[0])
    group = _zarr_group(zarr_path)
    time_chunk = max(1, min(64, values.shape[0]))
    _create_array(
        group,
        "X",
        np.asarray(values, dtype=np.float32),
        (time_chunk, len(tickers), len(feature_names)),
        major_version,
    )
    _create_array(
        group,
        "asset_valid",
        np.asarray(asset_valid, dtype=np.bool_),
        (max(1, min(256, values.shape[0])), len(tickers)),
        major_version,
    )
    _create_array(
        group,
        "Close",
        np.asarray(close_prices, dtype=np.float32),
        (max(1, min(256, values.shape[0])), len(tickers)),
        major_version,
    )
    group.attrs["feature_names"] = list(feature_names)
    group.attrs["tickers"] = list(tickers)

    manifest = metadata["manifest"]
    normalization = metadata["normalization"]
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (output_dir / "normalization.json").write_text(
        json.dumps(normalization, indent=2), encoding="utf-8"
    )
    (output_dir / "tickers.json").write_text(
        json.dumps(list(tickers), indent=2), encoding="utf-8"
    )
    (output_dir / "feature_names.json").write_text(
        json.dumps(list(feature_names), indent=2), encoding="utf-8"
    )
    pd.Series(dates.strftime("%Y-%m-%d"), name="Date").to_csv(
        output_dir / "dates.csv", index=False
    )
    return zarr_path
