from __future__ import annotations

import numpy as np

from jepa_skripsi.downstream.xgboost_return import (
    build_return_matrix,
    predict_return_horizon,
    pooled_rmse,
)


class TinyReturnDataset:
    def __init__(self) -> None:
        self.samples = [
            {
                "features": np.arange(12, dtype=np.float32).reshape(2, 2, 3),
                "asset_mask": np.array([[True, True], [True, False]]),
                "targets": np.array(
                    [[0.01, 0.02, 0.03], [0.04, 0.0, 0.06]],
                    dtype=np.float32,
                ),
                "target_mask": np.array(
                    [[True, True, True], [True, False, True]]
                ),
                "base_close": np.array([10.0, 20.0]),
                "future_close": np.array(
                    [[10.1, 10.2, 10.3], [20.4, np.nan, 21.2]]
                ),
                "origin_date": "2024-01-02",
            },
            {
                "features": np.arange(12, 24, dtype=np.float32).reshape(2, 2, 3),
                "asset_mask": np.ones((2, 2), dtype=bool),
                "targets": np.array(
                    [[0.05, 0.06, 0.07], [0.08, 0.09, 0.10]],
                    dtype=np.float32,
                ),
                "target_mask": np.ones((2, 3), dtype=bool),
                "base_close": np.array([11.0, 21.0]),
                "future_close": np.array(
                    [[11.5, 11.6, 11.7], [21.8, 21.9, 22.0]]
                ),
                "origin_date": "2024-01-03",
            },
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return self.samples[index]


class FakeDMatrix:
    def __init__(self, features: np.ndarray) -> None:
        self.features = features


class FakeXGBoost:
    DMatrix = FakeDMatrix


class ConstantPredictor:
    best_iteration = 4

    def predict(self, matrix: FakeDMatrix, *, iteration_range: tuple[int, int]):
        assert iteration_range == (0, 5)
        return np.full(len(matrix.features), 0.5, dtype=np.float32)


def test_return_matrix_flattens_ticker_contexts_and_preserves_masks() -> None:
    matrix = build_return_matrix(TinyReturnDataset(), ticker_count=2)

    assert matrix.features.shape == (4, 2 * 3 + 2 + 2)
    assert matrix.targets.shape == (4, 3)
    assert matrix.target_mask.shape == (4, 3)
    assert matrix.origin_dates.tolist() == ["2024-01-02", "2024-01-03"]
    np.testing.assert_array_equal(
        matrix.target_mask,
        [
            [True, True, True],
            [True, False, True],
            [True, True, True],
            [True, True, True],
        ],
    )
    np.testing.assert_array_equal(matrix.features[0, -2:], [1.0, 0.0])
    np.testing.assert_array_equal(matrix.features[1, -2:], [0.0, 1.0])


def test_return_predictions_only_populate_valid_rows_for_selected_horizon() -> None:
    matrix = build_return_matrix(TinyReturnDataset(), ticker_count=2)
    predictions = predict_return_horizon(
        ConstantPredictor(),
        matrix,
        horizon_index=1,
        xgboost_module=FakeXGBoost,
    )

    assert predictions.shape == (2, 2)
    np.testing.assert_array_equal(
        predictions,
        [[0.5, 0.0], [0.5, 0.5]],
    )


def test_pooled_rmse_weights_horizons_by_valid_observation_count() -> None:
    # One error of 2.0 across one row and four zero errors across four rows.
    np.testing.assert_allclose(pooled_rmse(4.0, 5), np.sqrt(0.8))


def test_pooled_rmse_rejects_empty_or_invalid_error_totals() -> None:
    for squared_error_sum, valid_count in ((0.0, 0), (-1.0, 1), (np.nan, 1)):
        try:
            pooled_rmse(squared_error_sum, valid_count)
        except ValueError:
            continue
        raise AssertionError("Invalid pooled RMSE inputs must raise ValueError.")
