from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jepa_skripsi.downstream.volatility import (
    VolatilityWindowDataset,
    calculate_volatility_metrics,
)


def _volatility_dataset() -> tuple[VolatilityWindowDataset, np.ndarray]:
    returns = np.zeros((70, 2), dtype=np.float64)
    returns[:, 0] = np.sin(np.arange(70) * 0.31) * 0.02
    returns[:, 1] = np.cos(np.arange(70) * 0.17) * 0.01
    close = 100.0 * np.exp(np.vstack([np.zeros((1, 2)), np.cumsum(returns, axis=0)]))
    features = np.zeros((71, 2, 3), dtype=np.float32)
    asset_valid = np.ones((71, 2), dtype=bool)
    dates = pd.date_range("2020-01-01", periods=71)
    dataset = VolatilityWindowDataset(
        features,
        close,
        asset_valid,
        dates,
        {"start_idx": 0, "end_idx": 71},
        "test",
        context_length=21,
        volatility_window=21,
    )
    return dataset, returns


def test_forward_volatility_and_persistence_use_disjoint_past_and_future_returns() -> None:
    dataset, returns = _volatility_dataset()
    origin = 35
    sample_index = int(np.flatnonzero(dataset.origins == origin)[0])

    sample = dataset[sample_index]
    expected_past = returns[origin - 21 : origin]
    expected_future = returns[origin : origin + 21]

    np.testing.assert_allclose(
        sample["baseline_predictions"][:, 0],
        np.std(expected_past, axis=0, ddof=1),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        sample["raw_targets"][:, 0],
        np.std(expected_future, axis=0, ddof=1),
        rtol=1e-6,
    )
    assert sample["target_mask"].all()
    assert sample["features"].shape == (21, 2, 3)
    assert sample["targets"].shape == (2, 1)


def test_volatility_labels_and_history_are_kept_inside_each_split() -> None:
    dataset, _ = _volatility_dataset()
    split_start, split_end = 10, 60
    split_dataset = VolatilityWindowDataset(
        dataset.features,
        dataset.close_prices,
        dataset.asset_valid,
        dataset.dates,
        {"start_idx": split_start, "end_idx": split_end},
        "validation",
        context_length=21,
        volatility_window=21,
    )

    assert split_dataset.origins[0] == split_start + 21
    assert split_dataset.origins[-1] == split_end - 22
    for origin in split_dataset.origins:
        assert origin - 21 >= split_start
        assert origin + 21 < split_end


def test_calculate_volatility_metrics_uses_only_valid_origin_asset_pairs() -> None:
    targets = np.asarray([[[0.01], [0.03]], [[0.02], [0.04]]])
    predictions = np.asarray([[[0.02], [0.02]], [[0.04], [0.00]]])
    mask = np.asarray([[[True], [False]], [[True], [True]]])

    metrics = calculate_volatility_metrics(targets, predictions, mask)

    assert metrics["n_valid"] == 3
    assert metrics["mae"] == pytest.approx(0.07 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(0.0007))


def test_calculate_volatility_metrics_rejects_empty_valid_mask() -> None:
    values = np.zeros((1, 1, 1))

    with pytest.raises(ValueError, match="No valid volatility"):
        calculate_volatility_metrics(values, values, np.zeros_like(values, dtype=bool))
