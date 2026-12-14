from __future__ import annotations

from pathlib import Path

import numpy as np

from jepa_skripsi.downstream.xgboost_panel_return import (
    PanelTargetPCA,
    build_panel_quantile_matrices,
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


def test_panel_target_pca_reconstructs_and_reloads_low_rank_targets(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    latent = rng.normal(size=(12, 2)).astype(np.float32)
    components = rng.normal(size=(2, 8)).astype(np.float32)
    targets = latent @ components + np.arange(8, dtype=np.float32)
    mask = np.ones_like(targets, dtype=bool)

    transform = PanelTargetPCA.fit(
        targets, mask, n_components=2, random_state=42
    )
    transformed = transform.transform(targets, mask)
    reconstructed = transform.inverse_transform(transformed)

    assert transform.component_count == 2
    assert transform.explained_variance_ratio > 0.999
    np.testing.assert_allclose(reconstructed, targets, atol=1e-4)
    transform_path = tmp_path / "target_pca.npz"
    transform.save(str(transform_path))
    reloaded = PanelTargetPCA.load(str(transform_path))
    np.testing.assert_allclose(reloaded.mean, transform.mean)
    np.testing.assert_allclose(reloaded.components, transform.components)
    assert reloaded.explained_variance_ratio == transform.explained_variance_ratio


def test_xgboost_low_rank_panel_model_reloads_and_decodes_full_output(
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
    transform = PanelTargetPCA.fit(
        train_targets, train_mask, n_components=4, random_state=42
    )
    train_labels = transform.transform(train_targets, train_mask)
    validation_labels = transform.transform(validation_targets, validation_mask)
    max_bin = 16
    train_matrix, validation_matrix = build_panel_quantile_matrices(
        xgb,
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        max_bin=max_bin,
        nthread=1,
    )
    for train_cut, validation_cut in zip(
        train_matrix.get_quantile_cut(), validation_matrix.get_quantile_cut()
    ):
        np.testing.assert_array_equal(train_cut, validation_cut)

    def validation_metric(prediction: np.ndarray, _matrix):
        prediction = prediction.reshape(validation_labels.shape)
        return (
            "latent_rmse",
            float(np.sqrt(np.square(prediction - validation_labels).mean())),
        )

    evaluation_history = {}
    booster = xgb.train(
        {
            "tree_method": "hist",
            "multi_strategy": "multi_output_tree",
            "objective": "reg:squarederror",
            "num_target": transform.component_count,
            "max_depth": 2,
            "max_bin": max_bin,
            "base_score": 0.0,
            "nthread": 1,
            "disable_default_eval_metric": 1,
        },
        train_matrix,
        num_boost_round=5,
        evals=[(validation_matrix, "validation")],
        custom_metric=validation_metric,
        early_stopping_rounds=2,
        evals_result=evaluation_history,
        verbose_eval=False,
    )

    assert evaluation_history["validation"]["latent_rmse"]
    model_path = tmp_path / "lowrank_multioutput.json"
    booster.save_model(model_path)
    loaded_booster = xgb.Booster()
    loaded_booster.load_model(model_path)
    latent_prediction = loaded_booster.predict(
        xgb.DMatrix(validation_features, nthread=1),
        iteration_range=(0, booster.best_iteration + 1),
    )
    np.testing.assert_allclose(
        latent_prediction,
        booster.predict(
            validation_matrix, iteration_range=(0, booster.best_iteration + 1)
        ),
    )
    decoded_prediction = transform.inverse_transform(
        latent_prediction.reshape(validation_labels.shape)
    )
    assert decoded_prediction.shape == validation_targets.shape
    assert np.isfinite(decoded_prediction).all()
    assert np.isfinite(
        masked_rmse(
            decoded_prediction.reshape(6, 100, 100),
            validation_targets.reshape(6, 100, 100),
            validation_mask.reshape(6, 100, 100),
        )
    )
