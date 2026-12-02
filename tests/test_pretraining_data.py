from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jepa_skripsi.data.zarr_io import write_processed_dataset
from jepa_skripsi.pretraining.data import CrossSectionDataset, MarketMaskCollator


def _write_dataset(tmp_path) -> None:
    values = np.arange(6 * 3 * 2, dtype=np.float32).reshape(6, 3, 2)
    values[2, 1, 0] = np.nan
    valid = np.ones((6, 3), dtype=bool)
    valid[3, 2] = False
    closes = np.full((6, 3), 10.0, dtype=np.float32)
    manifest = {"splits": {"train": {"start_idx": 1, "end_idx": 5}}}
    write_processed_dataset(
        tmp_path,
        values,
        valid,
        closes,
        pd.date_range("2020-01-01", periods=6),
        ["AAA", "BBB", "CCC"],
        ["f1", "f2"],
        {"manifest": manifest, "normalization": {}},
    )


def test_cross_section_dataset_reads_train_split_and_sanitizes_invalid_values(
    tmp_path,
) -> None:
    _write_dataset(tmp_path)
    dataset = CrossSectionDataset(tmp_path / "features.zarr", max_assets=3)

    assert len(dataset) == 4
    assert dataset.num_features == 2
    first = dataset._read_numpy_item(0)
    assert first["X"].tolist() == [[6.0, 7.0], [8.0, 9.0], [10.0, 11.0]]
    assert first["mask"].tolist() == [True, True, True]

    invalid = dataset._read_numpy_item(1)
    assert invalid["mask"].tolist() == [True, False, True]
    assert np.array_equal(invalid["X"][1], np.zeros(2, dtype=np.float32))
    invalid_asset = dataset._read_numpy_item(2)
    assert invalid_asset["mask"].tolist() == [True, True, False]


def test_cross_section_dataset_rejects_out_of_range_indices(tmp_path) -> None:
    _write_dataset(tmp_path)
    dataset = CrossSectionDataset(tmp_path / "features.zarr")

    with pytest.raises(IndexError):
        dataset._read_numpy_item(-1)
    with pytest.raises(IndexError):
        dataset._read_numpy_item(len(dataset))


@pytest.mark.parametrize(
    "weights",
    [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
)
def test_structured_masks_respect_visible_ratio(weights) -> None:
    np.random.seed(4)
    collator = MarketMaskCollator(
        clip_length=7,
        num_tokens=5,
        min_visible_ratio=0.3,
        causal_ratio=0.0,
        block_type_weights=weights,
    )

    masks = collator.sample_visible_masks(8)

    assert masks.shape == (8, 7, 5)
    visible_counts = masks.sum(axis=(1, 2))
    assert (visible_counts >= 11).all()
    assert (visible_counts < 35).all()


def test_causal_masks_show_a_prefix_and_hide_future_days() -> None:
    np.random.seed(9)
    collator = MarketMaskCollator(
        clip_length=7,
        num_tokens=3,
        min_visible_ratio=0.3,
        causal_ratio=1.0,
    )

    masks = collator.sample_visible_masks(10)

    for mask in masks:
        visible_days = mask.all(axis=1)
        first_hidden = np.flatnonzero(~visible_days)[0]
        assert visible_days[:first_hidden].all()
        assert not visible_days[first_hidden:].any()
        assert mask.sum() >= 7


def test_mask_ratio_must_leave_at_least_one_hidden_token() -> None:
    with pytest.raises(ValueError, match="leave at least one masked token"):
        MarketMaskCollator(
            clip_length=2,
            num_tokens=1,
            min_visible_ratio=0.99,
        )
