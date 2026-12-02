"""Project-owned Zarr data adapter and structured JEPA masking."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import zarr


class CrossSectionDataset:
    """Read one training day at a time from the project's processed Zarr."""

    def __init__(
        self,
        zarr_path: str | Path,
        split: str = "train",
        max_assets: int | None = None,
    ) -> None:
        self.zarr_path = Path(zarr_path)
        if not self.zarr_path.exists():
            raise FileNotFoundError(f"Pretraining Zarr not found: {self.zarr_path}")

        manifest_path = self.zarr_path.parent / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Zarr manifest not found next to dataset: {manifest_path}"
            )
        with manifest_path.open(encoding="utf-8") as file:
            manifest = json.load(file)

        splits = manifest.get("splits")
        if not isinstance(splits, dict) or split not in splits:
            raise ValueError(f"Manifest does not define the {split!r} split.")
        split_info = splits[split]
        self.start_idx = int(split_info["start_idx"])
        self.end_idx = int(split_info["end_idx"])

        group = zarr.open_group(str(self.zarr_path), mode="r")
        if "X" not in group or "asset_valid" not in group:
            raise ValueError(
                "Pretraining Zarr must contain X and asset_valid arrays."
            )
        feature_shape = group["X"].shape
        validity_shape = group["asset_valid"].shape
        if len(feature_shape) != 3 or validity_shape != feature_shape[:2]:
            raise ValueError(
                "Pretraining arrays must have shapes X=[T,N,F] and "
                "asset_valid=[T,N]."
            )
        if self.start_idx < 0 or self.end_idx > feature_shape[0]:
            raise ValueError("Training split indices are outside the Zarr arrays.")
        if self.end_idx <= self.start_idx:
            raise ValueError("Training split must contain at least one date.")

        asset_count = int(feature_shape[1])
        self.max_assets = asset_count if max_assets is None else int(max_assets)
        if self.max_assets <= 0 or self.max_assets > asset_count:
            raise ValueError(
                f"max_assets must be between 1 and {asset_count}, "
                f"got {self.max_assets}."
            )
        self.num_features = int(feature_shape[2])
        self._group: Any | None = None

    def __len__(self) -> int:
        return self.end_idx - self.start_idx

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_group"] = None
        return state

    def _read_numpy_item(self, index: int) -> dict[str, np.ndarray]:
        if index < 0 or index >= len(self):
            raise IndexError(f"Training-day index out of range: {index}")
        if self._group is None:
            self._group = zarr.open_group(str(self.zarr_path), mode="r")

        date_index = self.start_idx + index
        values = np.array(
            self._group["X"][date_index, : self.max_assets, :],
            dtype=np.float32,
            copy=True,
        )
        valid = np.array(
            self._group["asset_valid"][date_index, : self.max_assets],
            dtype=np.bool_,
            copy=True,
        )
        valid &= np.isfinite(values).all(axis=1)
        values[~valid] = 0.0
        return {"X": values, "mask": valid}

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self._read_numpy_item(index)
        import torch

        return {
            "X": torch.from_numpy(item["X"]),
            "mask": torch.from_numpy(item["mask"]),
        }


class MarketMaskCollator:
    """Sample visible-token masks using the project's structured mask design.

    True means visible to the context encoder; False means predicted by JEPA.
    The three block patterns are sampled according to ``block_type_weights``.
    Causal samples expose a prefix of time and mask its future suffix.
    """

    _BLOCK_TYPES = ("time_span_slots", "full_days", "full_slots")

    def __init__(
        self,
        clip_length: int,
        num_tokens: int,
        min_visible_ratio: float = 0.3,
        causal_ratio: float = 0.3,
        block_type_weights: tuple[float, ...] | list[float] = (1.0, 1.0, 1.0),
    ) -> None:
        if clip_length < 2 or num_tokens < 1:
            raise ValueError("clip_length must be >= 2 and num_tokens must be positive.")
        if not 0.0 < min_visible_ratio < 1.0:
            raise ValueError("min_visible_ratio must be strictly between 0 and 1.")
        if not 0.0 <= causal_ratio <= 1.0:
            raise ValueError("causal_ratio must be between 0 and 1.")
        if math.ceil(min_visible_ratio * clip_length * num_tokens) >= (
            clip_length * num_tokens
        ):
            raise ValueError("min_visible_ratio must leave at least one masked token.")
        if causal_ratio > 0 and math.ceil(min_visible_ratio * clip_length) >= clip_length:
            raise ValueError(
                "The visible ratio leaves no room for a causal masked suffix."
            )

        weights = np.asarray(block_type_weights, dtype=np.float64)
        if (
            weights.shape != (len(self._BLOCK_TYPES),)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError(
                "block_type_weights must contain three finite nonnegative "
                "weights with a positive sum."
            )

        self.clip_length = int(clip_length)
        self.num_tokens = int(num_tokens)
        self.min_visible_ratio = float(min_visible_ratio)
        self.causal_ratio = float(causal_ratio)
        self.block_type_probabilities = weights / weights.sum()

    def _make_causal_mask(self) -> np.ndarray:
        visible_days = np.random.randint(
            math.ceil(self.min_visible_ratio * self.clip_length),
            self.clip_length,
        )
        mask = np.zeros((self.clip_length, self.num_tokens), dtype=np.bool_)
        mask[:visible_days] = True
        return mask

    def _make_block_mask(self, block_type: str) -> np.ndarray:
        mask = np.ones((self.clip_length, self.num_tokens), dtype=np.bool_)
        if block_type == "time_span_slots":
            span = np.random.randint(1, self.clip_length + 1)
            slot_count = np.random.randint(1, self.num_tokens + 1)
            start = np.random.randint(0, self.clip_length - span + 1)
            slots = np.random.choice(self.num_tokens, size=slot_count, replace=False)
            mask[start : start + span, slots] = False
        elif block_type == "full_days":
            max_days = max(
                1,
                int((1.0 - self.min_visible_ratio) * self.clip_length),
            )
            day_count = np.random.randint(1, max_days + 1)
            days = np.random.choice(self.clip_length, size=day_count, replace=False)
            mask[days, :] = False
        elif block_type == "full_slots":
            max_slots = max(
                1,
                int((1.0 - self.min_visible_ratio) * self.num_tokens),
            )
            slot_count = np.random.randint(1, max_slots + 1)
            slots = np.random.choice(self.num_tokens, size=slot_count, replace=False)
            mask[:, slots] = False
        else:
            raise ValueError(f"Unknown structured mask type: {block_type}")

        return self._enforce_visible_ratio(mask)

    def _enforce_visible_ratio(self, mask: np.ndarray) -> np.ndarray:
        flat = mask.reshape(-1)
        total = flat.size
        minimum_visible = max(1, math.ceil(self.min_visible_ratio * total))
        hidden_indices = np.flatnonzero(~flat)
        max_hidden = total - minimum_visible
        if hidden_indices.size > max_hidden:
            keep_hidden = np.random.choice(
                hidden_indices, size=max_hidden, replace=False
            )
            flat[:] = True
            flat[keep_hidden] = False
        elif hidden_indices.size == 0:
            flat[np.random.randint(total)] = False
        return flat.reshape(mask.shape)

    def sample_visible_masks(self, batch_size: int) -> np.ndarray:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        masks = np.empty(
            (batch_size, self.clip_length, self.num_tokens), dtype=np.bool_
        )
        for batch_index in range(batch_size):
            if np.random.random() < self.causal_ratio:
                mask = self._make_causal_mask()
            else:
                block_type = str(
                    np.random.choice(
                        self._BLOCK_TYPES, p=self.block_type_probabilities
                    )
                )
                mask = self._make_block_mask(block_type)
            masks[batch_index] = mask
        return masks

    def __call__(self, batch_size: int) -> Any:
        import torch

        return torch.from_numpy(self.sample_visible_masks(batch_size))
