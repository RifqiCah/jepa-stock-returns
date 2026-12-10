from __future__ import annotations

import numpy as np

from jepa_skripsi.downstream.xgboost_volatility import (
    build_training_matrix,
    collect_dataset_predictions,
)


class TinyVolatilityDataset:
    def __init__(self) -> None:
        self.samples = [
            {
                "features": np.arange(12, dtype=np.float32).reshape(3, 2, 2),
                "asset_mask": np.array(
                    [[True, True], [True, False], [True, True]]
                ),
                "target_mask": np.array([[True], [False]]),
                "raw_targets": np.array([[0.02], [0.0]]),
                "baseline_predictions": np.array([[0.01], [0.0]]),
                "origin_date": "2024-01-02",
            },
            {
                "features": np.arange(12, 24, dtype=np.float32).reshape(3, 2, 2),
                "asset_mask": np.ones((3, 2), dtype=bool),
                "target_mask": np.array([[True], [True]]),
                "raw_targets": np.array([[0.03], [0.04]]),
                "baseline_predictions": np.array([[0.02], [0.03]]),
                "origin_date": "2024-01-03",
            },
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return self.samples[index]


class ConstantLogPredictor:
    def predict(self, features):
        return np.zeros(len(features), dtype=np.float32)


def test_xgboost_matrix_has_one_row_per_valid_ticker_origin() -> None:
    dataset = TinyVolatilityDataset()
    matrix, targets = build_training_matrix(dataset, ticker_count=2, epsilon=1e-8)

    assert matrix.shape == (3, 11)
    assert targets.shape == (3,)
    np.testing.assert_allclose(
        targets,
        np.log(np.asarray([0.02, 0.03, 0.04], dtype=np.float32) + 1e-8),
        rtol=1e-6,
    )
    np.testing.assert_array_equal(matrix[0, -2:], [1.0, 0.0])
    np.testing.assert_array_equal(matrix[1, -2:], [1.0, 0.0])
    np.testing.assert_array_equal(matrix[2, -2:], [0.0, 1.0])


def test_xgboost_predictions_preserve_volatility_artifact_alignment() -> None:
    predictions = collect_dataset_predictions(
        ConstantLogPredictor(),
        TinyVolatilityDataset(),
        ticker_count=2,
        epsilon=1e-8,
    )

    assert predictions["predictions"].shape == (2, 2, 1)
    assert predictions["target_mask"].sum() == 3
    assert predictions["origin_dates"].tolist() == ["2024-01-02", "2024-01-03"]
    np.testing.assert_allclose(
        predictions["predictions"][predictions["target_mask"]],
        1.0 - 1e-8,
        rtol=1e-6,
    )
