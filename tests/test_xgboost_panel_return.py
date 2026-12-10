from __future__ import annotations

from pathlib import Path

import numpy as np

from jepa_skripsi.downstream.xgboost_panel_return import (
    build_panel_return_matrix,
    masked_rmse,
    masked_squared_error_gradients,
)


class TinyPanelDataset:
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


def test_panel_matrix_includes_every_asset_and_context_validity() -> None:
    matrix = build_panel_return_matrix(TinyPanelDataset(), ticker_count=2)

    assert matrix.features.shape == (2, 2 * 2 * 3 + 2 * 2)
    assert matrix.targets.shape == (2, 2, 3)
    assert matrix.target_mask.shape == (2, 2, 3)
    np.testing.assert_array_equal(matrix.features[0, :12], np.arange(12))
    np.testing.assert_array_equal(
        matrix.features[0, 12:], [1.0, 1.0, 1.0, 0.0]
    )
    np.testing.assert_allclose(matrix.targets[0, 1], [0.04, 0.0, 0.06])
    np.testing.assert_array_equal(
        matrix.target_mask[0, 1], [True, False, True]
    )


def test_masked_multioutput_objective_and_rmse_ignore_invalid_targets() -> None:
    target = np.array([[1.0, 100.0], [3.0, 4.0]], dtype=np.float32)
    prediction = np.array([[2.0, -50.0], [1.0, 6.0]], dtype=np.float32)
    mask = np.array([[True, False], [True, True]])

    gradient, hessian = masked_squared_error_gradients(
        prediction, target, mask
    )

    np.testing.assert_array_equal(gradient, [[1.0, 0.0], [-2.0, 2.0]])
    np.testing.assert_array_equal(hessian, [[1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(masked_rmse(prediction, target, mask), np.sqrt(3.0))


def test_xgboost_vector_tree_trains_and_reloads_masked_multioutput_model(
    tmp_path: Path,
) -> None:
    import xgboost as xgb

    rng = np.random.default_rng(42)
    features = rng.normal(size=(24, 6)).astype(np.float32)
    targets = rng.normal(size=(24, 100 * 100)).astype(np.float32)
    target_mask = rng.random(size=targets.shape) > 0.15
    train_features, validation_features = features[:18], features[18:]
    train_targets, validation_targets = targets[:18], targets[18:]
    train_mask, validation_mask = target_mask[:18], target_mask[18:]
    train_labels = np.where(train_mask, train_targets, 0.0)
    validation_labels = np.where(validation_mask, validation_targets, 0.0)
    train_matrix = xgb.DMatrix(train_features, label=train_labels)
    validation_matrix = xgb.DMatrix(
        validation_features, label=validation_labels
    )

    def objective(prediction: np.ndarray, _matrix):
        prediction = prediction.reshape(train_targets.shape)
        return masked_squared_error_gradients(
            prediction, train_targets, train_mask
        )

    def validation_metric(prediction: np.ndarray, _matrix):
        prediction = prediction.reshape(validation_targets.shape)
        return (
            "masked_rmse",
            masked_rmse(prediction, validation_targets, validation_mask),
        )

    evaluation_history = {}
    booster = xgb.train(
        {
            "tree_method": "hist",
            "multi_strategy": "multi_output_tree",
            "objective": "reg:squarederror",
            "num_target": targets.shape[1],
            "max_depth": 2,
            "base_score": 0.0,
            "nthread": 1,
            "disable_default_eval_metric": 1,
        },
        train_matrix,
        num_boost_round=5,
        evals=[(validation_matrix, "validation")],
        obj=objective,
        custom_metric=validation_metric,
        early_stopping_rounds=2,
        evals_result=evaluation_history,
        verbose_eval=False,
    )

    assert evaluation_history["validation"]["masked_rmse"]
    model_path = tmp_path / "multioutput.json"
    booster.save_model(model_path)
    loaded_booster = xgb.Booster()
    loaded_booster.load_model(model_path)
    prediction = loaded_booster.predict(
        validation_matrix,
        iteration_range=(0, booster.best_iteration + 1),
    )
    assert prediction.shape == validation_targets.shape
    assert np.isfinite(prediction).all()
