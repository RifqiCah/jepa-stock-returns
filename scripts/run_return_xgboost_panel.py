"""Train full-panel multi-output XGBoost cumulative-return forecasts for ID-100."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from jepa_skripsi.downstream.evaluation import (  # noqa: E402
    calculate_metrics,
    calculate_total_metrics,
    reconstruct_price_forecasts,
    save_predictions,
    training_volatility_groups,
)
from jepa_skripsi.downstream.windows import (  # noqa: E402
    load_forecast_window_dataset,
)
from jepa_skripsi.downstream.xgboost_panel_return import (  # noqa: E402
    PANEL_TRAINING_MATRIX,
    PanelTargetPCA,
    PanelReturnSplit,
    build_panel_quantile_matrices,
    build_panel_return_matrix,
    masked_rmse,
)
from run_return_xgboost import (  # noqa: E402
    _append_evaluation_rows,
    _archive_results,
    _resolve_path,
    _write_csv,
    _write_json,
    _write_seed_summary,
)


def _read_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping in {path}.")
    data = config.get("data", {})
    if (
        data.get("market") != "id"
        or int(data.get("max_assets", 0)) != 100
        or int(data.get("context_length", 0)) != 21
        or int(data.get("max_horizon", 0)) != 100
        or data.get("target") != "cumulative_log_return"
    ):
        raise ValueError(
            "Panel XGBoost config must target ID-100 cumulative log-return "
            "with context 21 and horizons H1-H100."
        )
    xgboost_config = config.get("xgboost", {})
    device = xgboost_config.get("device", "cpu")
    if (
        xgboost_config.get("objective") != "reg:squarederror"
        or xgboost_config.get("tree_method") != "hist"
        or xgboost_config.get("multi_strategy") != "multi_output_tree"
        or device not in ("cpu", "cuda")
        or int(xgboost_config.get("n_estimators", 0)) <= 0
        or int(xgboost_config.get("early_stopping_rounds", 0)) <= 0
        or int(xgboost_config.get("n_jobs", 0)) <= 0
    ):
        raise ValueError(
            "Invalid multi-output XGBoost configuration; device must be "
            "'cpu' or 'cuda'."
        )
    if int(config.get("target_pca", {}).get("n_components", 0)) <= 0:
        raise ValueError("target_pca.n_components must be positive.")

    tuning = config.get("tuning", {})
    candidates = tuning.get("candidates", [])
    candidate_ids = [
        candidate.get("id") for candidate in candidates if isinstance(candidate, dict)
    ]
    if (
        not candidates
        or len(candidate_ids) != len(candidates)
        or any(not candidate_id for candidate_id in candidate_ids)
        or len(set(candidate_ids)) != len(candidate_ids)
    ):
        raise ValueError("Tuning must define unique candidate IDs.")
    for candidate in candidates:
        if (
            int(candidate.get("max_depth", 0)) <= 0
            or float(candidate.get("learning_rate", 0.0)) <= 0
        ):
            raise ValueError(f"Invalid XGBoost tuning candidate: {candidate}")
    return config


def _load_datasets(
    config: dict[str, Any], *, include_test: bool = True
) -> dict[str, PanelReturnSplit]:
    data = config["data"]
    dataset_dir = _resolve_path(data["zarr_path"]).parent
    datasets: dict[str, PanelReturnSplit] = {}
    split_names = ("train", "validation")
    if include_test:
        split_names += ("test",)
    for split_name in split_names:
        print(f"Preparing full-panel {split_name} matrix...", flush=True)
        dataset = load_forecast_window_dataset(
            dataset_dir,
            split_name,
            int(data["context_length"]),
            max_horizon=int(data["max_horizon"]),
        )
        panel = build_panel_return_matrix(
            dataset, ticker_count=int(data["max_assets"])
        )
        if panel.horizon_count != int(data["max_horizon"]):
            raise ValueError(f"{split_name} target horizon count is incorrect.")
        datasets[split_name] = panel
        print(
            f"Prepared {split_name}: {panel.origin_count} origins, "
            f"feature_width={panel.features.shape[1]}, "
            f"valid_labels={int(panel.target_mask.sum())}, "
            f"feature_memory={panel.features.nbytes / (1024**3):.2f} GiB.",
            flush=True,
        )
    return datasets


def _preflight(
    config: dict[str, Any],
    datasets: dict[str, PanelReturnSplit],
) -> None:
    data = config["data"]
    expected_width = (
        int(data["context_length"])
        * int(data["max_assets"])
        * int(data["feature_count"])
        + int(data["context_length"]) * int(data["max_assets"])
    )
    for split_name, dataset in datasets.items():
        if dataset.features.shape[1] != expected_width:
            raise ValueError(
                f"{split_name} full-panel width should be {expected_width}, "
                f"got {dataset.features.shape[1]}."
            )
        for horizon in range(dataset.horizon_count):
            if not dataset.target_mask[:, :, horizon].any():
                raise ValueError(
                    f"No valid {split_name} targets for H{horizon + 1}."
                )
    memory_gib = sum(
        dataset.features.nbytes
        + dataset.targets.nbytes
        + dataset.target_mask.nbytes
        + dataset.base_close.nbytes
        + dataset.future_close.nbytes
        + dataset.origin_dates.nbytes
        for dataset in datasets.values()
    ) / (1024**3)
    split_names = "/".join(datasets)
    origin_counts = "/".join(
        str(dataset.origin_count) for dataset in datasets.values()
    )
    print(
        "Full-panel XGBoost preflight passed: "
        f"feature_width={expected_width}, "
        f"origins({split_names})={origin_counts}, "
        f"outputs_per_origin="
        f"{int(data['max_assets']) * int(data['max_horizon'])}, "
        f"loaded_host_arrays={memory_gib:.2f} GiB (excludes XGBoost workspace).",
        flush=True,
    )


def _pilot_split(
    dataset: PanelReturnSplit, *, max_origins: int
) -> PanelReturnSplit:
    sample_count = min(dataset.origin_count, max_origins)
    indices = np.linspace(
        0, dataset.origin_count - 1, num=sample_count, dtype=np.int64
    )
    return PanelReturnSplit(
        features=dataset.features[indices],
        targets=dataset.targets[indices],
        target_mask=dataset.target_mask[indices],
        base_close=dataset.base_close[indices],
        future_close=dataset.future_close[indices],
        origin_dates=dataset.origin_dates[indices],
        origin_count=sample_count,
        ticker_count=dataset.ticker_count,
        horizon_count=dataset.horizon_count,
    )


def _model_paths(
    output_directory: Path,
    *,
    candidate_id: str | None,
    seed: int,
) -> tuple[Path, Path, Path]:
    if candidate_id is not None:
        model_directory = (
            output_directory / "tuning" / "models" / candidate_id
        )
        history_directory = (
            output_directory / "tuning" / "validation_history" / candidate_id
        )
        stem = "global_panel"
    else:
        model_directory = output_directory / "models" / f"seed_{seed}"
        history_directory = output_directory / "validation_history" / f"seed_{seed}"
        stem = "global_panel"
    return (
        model_directory / f"{stem}.json",
        model_directory / f"{stem}.metadata.json",
        history_directory / f"{stem}.csv",
    )


def _training_params(
    config: dict[str, Any],
    *,
    seed: int,
    parameter_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    settings = dict(config["xgboost"])
    settings.pop("n_estimators")
    settings.pop("early_stopping_rounds")
    settings.pop("n_jobs")
    settings.update(parameter_overrides or {})
    settings.setdefault("device", "cpu")
    settings.update(
        {
            "seed": seed,
            "num_target": int(config["target_pca"]["n_components"]),
            "nthread": int(config["xgboost"]["n_jobs"]),
            "disable_default_eval_metric": 1,
        }
    )
    return settings


def _validate_device_support(xgb: Any, device: str) -> None:
    if device == "cuda" and not xgb.build_info().get("USE_CUDA", False):
        raise RuntimeError(
            "GPU execution was requested, but this XGBoost installation "
            "does not report CUDA support. Install a CUDA-enabled XGBoost "
            "wheel and verify Kaggle GPU is enabled."
        )


def _target_transform_signature(transform: PanelTargetPCA) -> str:
    digest = hashlib.sha256()
    digest.update(transform.mean.tobytes())
    digest.update(transform.components.tobytes())
    return digest.hexdigest()


def _fit_global(
    *,
    xgb: Any,
    config: dict[str, Any],
    datasets: dict[str, PanelReturnSplit],
    target_transform: PanelTargetPCA,
    output_directory: Path,
    seed: int,
    candidate_id: str | None,
    parameter_overrides: dict[str, Any] | None,
    resume: bool,
) -> dict[str, Any]:
    model_path, metadata_path, history_path = _model_paths(
        output_directory,
        candidate_id=candidate_id,
        seed=seed,
    )
    params = _training_params(
        config, seed=seed, parameter_overrides=parameter_overrides
    )
    expected = {
        "seed": seed,
        "candidate_id": candidate_id,
        "params": params,
        "model_output_count": target_transform.component_count,
        "decoded_output_count": target_transform.output_width,
        "target_transform_signature": _target_transform_signature(
            target_transform
        ),
        "training_matrix": PANEL_TRAINING_MATRIX,
    }
    fit_label = (
        f"seed={seed}, global ID-100 panel"
        if candidate_id is None
        else f"candidate={candidate_id}, global ID-100 panel"
    )
    required_artifacts = [metadata_path, history_path]
    if candidate_id is None:
        required_artifacts.append(model_path)
    if any(path.exists() for path in required_artifacts):
        if not resume:
            raise FileExistsError(
                f"Fit artifacts already exist; use --resume: {metadata_path}"
            )
        if not all(path.is_file() for path in required_artifacts):
            raise FileNotFoundError(
                f"Partial fit artifacts cannot be resumed safely: {metadata_path}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(
                f"Saved model settings do not match this run: {metadata_path}"
            )
        print(f"Skipping completed {fit_label}.", flush=True)
        return metadata

    train = datasets["train"]
    validation = datasets["validation"]
    train_target = train.targets.reshape(train.origin_count, -1)
    train_mask = train.target_mask.reshape(train.origin_count, -1)
    validation_target = validation.targets.reshape(
        validation.origin_count, -1
    )
    validation_mask = validation.target_mask.reshape(
        validation.origin_count, -1
    )
    if not train_mask.any() or not validation_mask.any():
        raise ValueError(f"Insufficient valid labels for {fit_label}.")

    train_labels = target_transform.transform(train_target, train_mask)
    validation_labels = target_transform.transform(
        validation_target, validation_mask
    )
    max_bin = int(params.get("max_bin", 256))
    print(
        f"Building {PANEL_TRAINING_MATRIX} for {fit_label}: "
        f"train/validation={train.origin_count}/{validation.origin_count}, "
        f"feature_width={train.features.shape[1]}, max_bin={max_bin}, "
        f"max_depth={params['max_depth']}.",
        flush=True,
    )
    train_matrix, validation_matrix = build_panel_quantile_matrices(
        xgb,
        train.features,
        train_labels,
        validation.features,
        validation_labels,
        max_bin=max_bin,
        nthread=params["nthread"],
    )

    def validation_metric(
        prediction: np.ndarray, _matrix: Any
    ) -> tuple[str, float]:
        predictions = np.asarray(prediction, dtype=np.float32).reshape(
            validation_labels.shape
        )
        return "latent_rmse", float(
            np.sqrt(np.square(predictions - validation_labels).mean())
        )

    print(
        f"Training {fit_label}: origins={train.origin_count}, "
        f"model_outputs={train_labels.shape[1]}, "
        f"decoded_outputs={train_target.shape[1]}, "
        f"valid_labels={int(train_mask.sum())}.",
        flush=True,
    )
    evaluation_history: dict[str, dict[str, list[float]]] = {}
    started = time.monotonic()
    booster = xgb.train(
        params,
        train_matrix,
        num_boost_round=int(config["xgboost"]["n_estimators"]),
        evals=[(validation_matrix, "validation")],
        custom_metric=validation_metric,
        early_stopping_rounds=int(
            config["xgboost"]["early_stopping_rounds"]
        ),
        evals_result=evaluation_history,
        verbose_eval=100,
    )
    duration_seconds = time.monotonic() - started
    best_iteration = int(booster.best_iteration)
    best_latent_predictions = np.asarray(
        booster.predict(
            validation_matrix,
            iteration_range=(0, best_iteration + 1),
        ),
        dtype=np.float32,
    ).reshape(validation_labels.shape)
    best_panel_predictions = target_transform.inverse_transform(
        best_latent_predictions
    )
    best_validation_masked_rmse = masked_rmse(
        best_panel_predictions, validation_target, validation_mask
    )

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    if candidate_id is None:
        booster.save_model(model_path)
    history = [
        {"round": round_index + 1, "validation_latent_rmse": value}
        for round_index, value in enumerate(
            evaluation_history["validation"]["latent_rmse"]
        )
    ]
    _write_csv(history_path, history)
    metadata = {
        **expected,
        "best_iteration": best_iteration,
        "best_validation_masked_rmse": best_validation_masked_rmse,
        "best_validation_latent_rmse": float(
            evaluation_history["validation"]["latent_rmse"][best_iteration]
        ),
        "trained_rounds": len(history),
        "train_origins": train.origin_count,
        "validation_origins": validation.origin_count,
        "train_valid_labels": int(train_mask.sum()),
        "validation_valid_labels": int(validation_mask.sum()),
        "duration_seconds": duration_seconds,
        "xgboost_version": xgb.__version__,
    }
    _write_json(metadata_path, metadata)
    del train_matrix, validation_matrix, booster
    gc.collect()
    print(
        f"Finished {fit_label}: best_iteration={best_iteration}, "
        f"validation_masked_RMSE="
        f"{best_validation_masked_rmse:.8f}, "
        f"duration={duration_seconds:.1f}s.",
        flush=True,
    )
    return metadata


def _run_tuning(
    *,
    xgb: Any,
    config: dict[str, Any],
    datasets: dict[str, PanelReturnSplit],
    target_transform: PanelTargetPCA,
    output_directory: Path,
    resume: bool,
) -> dict[str, Any]:
    tuning = config["tuning"]
    tuning_seed = int(tuning["seed"])
    summary_rows: list[dict[str, Any]] = []

    for candidate in tuning["candidates"]:
        candidate_id = str(candidate["id"])
        candidate_params = {
            key: value for key, value in candidate.items() if key != "id"
        }
        metadata = _fit_global(
            xgb=xgb,
            config=config,
            datasets=datasets,
            target_transform=target_transform,
            output_directory=output_directory,
            seed=tuning_seed,
            candidate_id=candidate_id,
            parameter_overrides=candidate_params,
            resume=resume,
        )
        summary_rows.append(
            {
                "candidate_id": candidate_id,
                "max_depth": candidate_params["max_depth"],
                "learning_rate": candidate_params["learning_rate"],
                "pooled_validation_masked_rmse": metadata[
                    "best_validation_masked_rmse"
                ],
                "validation_valid_labels": metadata[
                    "validation_valid_labels"
                ],
                "best_iteration": metadata["best_iteration"],
            }
        )

    summary_rows.sort(
        key=lambda row: row["pooled_validation_masked_rmse"]
    )
    selected = summary_rows[0]
    selected_candidate = next(
        candidate
        for candidate in tuning["candidates"]
        if candidate["id"] == selected["candidate_id"]
    )
    selected_result = {
        **selected,
        "selected_params": {
            key: value
            for key, value in selected_candidate.items()
            if key != "id"
        },
        "selection_metric": "pooled_validation_masked_rmse",
        "tuning_seed": tuning_seed,
        "model_output_count": target_transform.component_count,
        "decoded_output_count": target_transform.output_width,
        "target_pca_explained_variance_ratio": (
            target_transform.explained_variance_ratio
        ),
        "test_used_for_selection": False,
    }
    tuning_directory = output_directory / "tuning"
    _write_csv(tuning_directory / "candidate_summary.csv", summary_rows)
    _write_json(tuning_directory / "selected_parameters.json", selected_result)
    print(
        f"Selected full-panel XGBoost parameters: "
        f"{selected_candidate['id']} "
        f"(pooled validation masked RMSE="
        f"{selected['pooled_validation_masked_rmse']:.8f}).",
        flush=True,
    )
    return selected_result


def _run_pilot(
    *,
    xgb: Any,
    config: dict[str, Any],
    datasets: dict[str, PanelReturnSplit],
    full_size: bool,
) -> None:
    pilot_config = dict(config)
    pilot_config["xgboost"] = dict(config["xgboost"])
    rounds = min(5, int(config["xgboost"]["n_estimators"]))
    pilot_config["xgboost"]["n_estimators"] = rounds
    candidate_overrides = None
    candidate_id = "pilot"
    if full_size:
        candidate = max(
            config["tuning"]["candidates"], key=lambda row: int(row["max_depth"])
        )
        candidate_id = f"full_size_pilot_{candidate['id']}"
        candidate_overrides = {
            key: value for key, value in candidate.items() if key != "id"
        }
        pilot_config["xgboost"]["early_stopping_rounds"] = rounds
        pilot_datasets = datasets
    else:
        pilot_config["xgboost"].update(
            {
                "early_stopping_rounds": 2,
                "max_depth": min(2, int(config["xgboost"]["max_depth"])),
            }
        )
        pilot_datasets = {
            "train": _pilot_split(datasets["train"], max_origins=256),
            "validation": _pilot_split(datasets["validation"], max_origins=64),
        }
    pilot_train = pilot_datasets["train"]
    target_transform = PanelTargetPCA.fit(
        pilot_train.targets.reshape(pilot_train.origin_count, -1),
        pilot_train.target_mask.reshape(pilot_train.origin_count, -1),
        n_components=int(config["target_pca"]["n_components"]),
        random_state=int(config["target_pca"].get("random_state", 42)),
    )
    print(
        "Fitted train-only target PCA for pilot: "
        f"components={target_transform.component_count}, "
        f"explained_variance_ratio="
        f"{target_transform.explained_variance_ratio:.4f}.",
        flush=True,
    )
    pilot_validation = pilot_datasets["validation"]
    validation_targets = pilot_validation.targets.reshape(
        pilot_validation.origin_count, -1
    )
    validation_mask = pilot_validation.target_mask.reshape(
        pilot_validation.origin_count, -1
    )
    validation_scores = target_transform.transform(
        validation_targets, validation_mask
    )
    reconstructed_targets = target_transform.inverse_transform(
        validation_scores
    )
    print(
        "Pilot validation reference (not a forecast): "
        "PCA reconstruction masked RMSE="
        f"{masked_rmse(reconstructed_targets, validation_targets, validation_mask):.8f}; "
        "zero-return masked RMSE="
        f"{masked_rmse(np.zeros_like(validation_targets), validation_targets, validation_mask):.8f}.",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="xgboost_panel_pilot_") as folder:
        _fit_global(
            xgb=xgb,
            config=pilot_config,
            datasets=pilot_datasets,
            target_transform=target_transform,
            output_directory=Path(folder),
            seed=int(config["tuning"]["seed"]),
            candidate_id=candidate_id,
            parameter_overrides=candidate_overrides,
            resume=False,
        )
    scope = (
        "full train and validation splits"
        if full_size
        else "sampled train and validation origins"
    )
    print(
        f"XGBoost pilot passed: {scope}, up to {rounds} boosting rounds. "
        "No persistent artifacts were kept.",
        flush=True,
    )


def _collect_seed_predictions(
    *,
    xgb: Any,
    output_directory: Path,
    datasets: dict[str, PanelReturnSplit],
    target_transform: PanelTargetPCA,
    seed: int,
) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    for split_name, dataset in datasets.items():
        matrix = xgb.DMatrix(dataset.features)
        model_path, metadata_path, _ = _model_paths(
            output_directory,
            candidate_id=None,
            seed=seed,
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        booster = xgb.Booster()
        booster.load_model(model_path)
        flat_predictions = np.asarray(
            booster.predict(
                matrix,
                iteration_range=(0, int(metadata["best_iteration"]) + 1),
            ),
            dtype=np.float32,
        )
        expected_shape = (dataset.origin_count, target_transform.component_count)
        if flat_predictions.shape != expected_shape:
            raise ValueError(
                f"Invalid low-rank XGBoost shape: {flat_predictions.shape}; "
                f"expected {expected_shape}."
            )
        if not np.isfinite(flat_predictions).all():
            raise ValueError("Low-rank XGBoost predictions are non-finite.")
        decoded_predictions = target_transform.inverse_transform(flat_predictions)
        prediction_panel = decoded_predictions.reshape(dataset.targets.shape)
        del booster
        del matrix
        predictions[split_name] = {
            "predictions": prediction_panel,
            "targets": dataset.targets,
            "target_mask": dataset.target_mask,
            "base_close": dataset.base_close,
            "future_close": dataset.future_close,
            "origin_dates": dataset.origin_dates,
        }
        gc.collect()
    return predictions


def _evaluate(
    *,
    xgb: Any,
    config: dict[str, Any],
    datasets: dict[str, PanelReturnSplit],
    target_transform: PanelTargetPCA,
    ticker_names: list[str],
    output_directory: Path,
    seeds: list[int],
) -> list[dict[str, Any]]:
    dataset_dir = _resolve_path(config["data"]["zarr_path"]).parent
    volatility_groups = (
        training_volatility_groups(dataset_dir)
        if config["evaluation"].get("group_by_volatility", False)
        else None
    )
    return_rows: list[dict[str, Any]] = []
    return_total_rows: list[dict[str, Any]] = []
    price_rows: list[dict[str, Any]] = []
    price_total_rows: list[dict[str, Any]] = []

    for seed in seeds:
        print(f"Evaluating full-panel XGBoost seed {seed}...", flush=True)
        split_predictions = _collect_seed_predictions(
            xgb=xgb,
            output_directory=output_directory,
            datasets=datasets,
            target_transform=target_transform,
            seed=seed,
        )
        for split_name, dataset in datasets.items():
            _append_evaluation_rows(
                split_name=split_name,
                seed_label=str(seed),
                predictor_name="xgboost_global_multioutput_panel",
                dataset=dataset,
                predictions=split_predictions[split_name],
                horizons=list(range(1, dataset.horizon_count + 1)),
                volatility_groups=volatility_groups,
                return_rows=return_rows,
                return_total_rows=return_total_rows,
                price_rows=price_rows,
                price_total_rows=price_total_rows,
            )

        if config["evaluation"].get("save_predictions", True):
            test_predictions = split_predictions["test"]
            price_forecasts = reconstruct_price_forecasts(test_predictions)
            save_predictions(
                output_directory / f"predictions_seed_{seed}.npz",
                test_predictions,
                ticker_names,
                price_forecasts=price_forecasts,
                price_currency=config["data"]["price_currency"],
            )
        del split_predictions
        gc.collect()

    for split_name, dataset in datasets.items():
        zero_predictions = np.zeros_like(dataset.targets, dtype=np.float32)
        baseline = {
            "predictions": zero_predictions,
            "targets": dataset.targets,
            "target_mask": dataset.target_mask,
            "base_close": dataset.base_close,
            "future_close": dataset.future_close,
            "origin_dates": dataset.origin_dates,
        }
        _append_evaluation_rows(
            split_name=split_name,
            seed_label="baseline",
            predictor_name="zero_return_baseline",
            dataset=dataset,
            predictions=baseline,
            horizons=list(range(1, dataset.horizon_count + 1)),
            volatility_groups=volatility_groups,
            return_rows=return_rows,
            return_total_rows=return_total_rows,
            price_rows=price_rows,
            price_total_rows=price_total_rows,
        )

    _write_csv(output_directory / "split_metrics.csv", return_rows)
    _write_csv(output_directory / "split_total_metrics.csv", return_total_rows)
    _write_csv(output_directory / "split_price_metrics.csv", price_rows)
    _write_csv(
        output_directory / "split_price_total_metrics.csv", price_total_rows
    )
    _write_csv(
        output_directory / "metrics.csv",
        [row for row in return_rows if row["split"] == "test"],
    )
    _write_csv(
        output_directory / "total_metrics.csv",
        [row for row in return_total_rows if row["split"] == "test"],
    )
    _write_csv(
        output_directory / "price_metrics.csv",
        [row for row in price_rows if row["split"] == "test"],
    )
    _write_csv(
        output_directory / "price_total_metrics.csv",
        [row for row in price_total_rows if row["split"] == "test"],
    )
    summary_groups = {
        "seed_horizon_summary.csv": (
            return_rows,
            ("split", "predictor", "group", "horizon"),
        ),
        "seed_total_summary.csv": (return_total_rows, ("split", "predictor")),
        "seed_price_horizon_summary.csv": (
            price_rows,
            ("split", "predictor", "group", "horizon"),
        ),
        "seed_price_total_summary.csv": (
            price_total_rows,
            ("split", "predictor"),
        ),
    }
    for filename, (rows, group_fields) in summary_groups.items():
        _write_seed_summary(
            rows, output_directory / filename, group_fields=group_fields
        )
    return return_total_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/downstream/forecast_id_xgboost_panel.yaml",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 63, 73])
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Override the configured XGBoost device.",
    )
    parser.add_argument("--output-directory", type=Path)
    check_mode = parser.add_mutually_exclusive_group()
    check_mode.add_argument("--preflight", action="store_true")
    check_mode.add_argument(
        "--pilot",
        action="store_true",
        help="Smoke-test low-rank panel training on sampled origins.",
    )
    check_mode.add_argument(
        "--full-size-pilot",
        action="store_true",
        help=(
            "Fit at most five rounds with full train/validation and the "
            "deepest tuning candidate."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a partial run using its existing output directory.",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Keep results unzipped for inclusion in another bundle.",
    )
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain unique seed values.")
    if args.resume and not args.output_directory:
        parser.error("--resume requires --output-directory.")
    pilot = args.pilot or args.full_size_pilot
    if (args.preflight or pilot) and (
        args.resume or args.output_directory or args.no_archive
    ):
        parser.error(
            "Preflight and pilot modes cannot be combined with output/resume options."
        )

    config = _read_config(_resolve_path(args.config))
    if args.device is not None:
        config["xgboost"]["device"] = args.device
    device = config["xgboost"].get("device", "cpu")
    xgb = None
    if not args.preflight or device == "cuda":
        try:
            import xgboost as xgb
        except ImportError as error:
            raise RuntimeError(
                "XGBoost is required; install dependencies from requirements.txt."
            ) from error
        version_parts = tuple(
            int(part) for part in xgb.__version__.split(".")[:2]
        )
        if version_parts < (2, 0):
            raise RuntimeError(
                "The multi_output_tree strategy requires XGBoost >= 2.0."
            )
        _validate_device_support(xgb, device)
        print(f"XGBoost device: {device}", flush=True)

    datasets = _load_datasets(config, include_test=not pilot)
    dataset_dir = _resolve_path(config["data"]["zarr_path"]).parent
    ticker_names = json.loads(
        (dataset_dir / "tickers.json").read_text(encoding="utf-8")
    )
    if len(ticker_names) != int(config["data"]["max_assets"]):
        raise ValueError("Ticker count does not match the configured asset count.")
    _preflight(config, datasets)
    if args.preflight:
        return 0

    if xgb is None:
        raise RuntimeError("XGBoost was not initialized for model training.")
    if pilot:
        _run_pilot(
            xgb=xgb,
            config=config,
            datasets=datasets,
            full_size=args.full_size_pilot,
        )
        return 0

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_tag = f"xgboost_panel_return_id100_{timestamp}"
    if args.output_directory is None:
        output_directory = _resolve_path(config["output"]["directory"]) / result_tag
    else:
        output_directory = _resolve_path(args.output_directory)
        result_tag = output_directory.name
    zip_path = PROJECT_ROOT.parent / f"{result_tag}.zip"
    run_signature = {
        "config": config,
        "seeds": args.seeds,
        "training_matrix": PANEL_TRAINING_MATRIX,
    }
    manifest_path = output_directory / "run_manifest.json"

    if args.resume:
        if not output_directory.is_dir() or not manifest_path.is_file():
            raise FileNotFoundError(
                "--resume requires an existing output directory with run_manifest.json."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("run_signature") != run_signature:
            raise ValueError("Saved configuration or seeds do not match.")
    else:
        if output_directory.exists() or (not args.no_archive and zip_path.exists()):
            raise FileExistsError(
                f"Refusing to overwrite existing output or ZIP for {result_tag}."
            )
        output_directory.mkdir(parents=True, exist_ok=False)
        _write_json(
            manifest_path,
            {
                "result_tag": result_tag,
                "status": "in_progress",
                "run_signature": run_signature,
            },
        )
        effective_config = dict(config)
        effective_config["data"] = dict(config["data"])
        effective_config["data"]["zarr_path"] = str(
            _resolve_path(config["data"]["zarr_path"])
        )
        (output_directory / "experiment_config.yaml").write_text(
            yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8"
        )

    target_transform_path = output_directory / "target_pca.npz"
    if args.resume:
        if not target_transform_path.is_file():
            raise FileNotFoundError(
                f"--resume requires the saved target transform: "
                f"{target_transform_path}"
            )
        target_transform = PanelTargetPCA.load(str(target_transform_path))
        if (
            target_transform.component_count
            != int(config["target_pca"]["n_components"])
            or target_transform.output_width
            != int(config["data"]["max_assets"])
            * int(config["data"]["max_horizon"])
        ):
            raise ValueError("Saved target PCA dimensions do not match config.")
    else:
        train = datasets["train"]
        target_transform = PanelTargetPCA.fit(
            train.targets.reshape(train.origin_count, -1),
            train.target_mask.reshape(train.origin_count, -1),
            n_components=int(config["target_pca"]["n_components"]),
            random_state=int(config["target_pca"].get("random_state", 42)),
        )
        target_transform.save(str(target_transform_path))
    print(
        "Train-only target PCA ready: "
        f"components={target_transform.component_count}/"
        f"{target_transform.output_width}, "
        f"explained_variance_ratio="
        f"{target_transform.explained_variance_ratio:.4f}.",
        flush=True,
    )

    tuning_fit_count = len(config["tuning"]["candidates"])
    final_fit_count = len(args.seeds)
    print(f"Output directory: {output_directory}", flush=True)
    print(
        f"Starting {tuning_fit_count + final_fit_count} model fits: "
        f"{tuning_fit_count} validation-tuning fits and "
        f"{final_fit_count} final global models.",
        flush=True,
    )
    selected_parameters = _run_tuning(
        xgb=xgb,
        config=config,
        datasets=datasets,
        target_transform=target_transform,
        output_directory=output_directory,
        resume=args.resume,
    )
    selected_params = selected_parameters["selected_params"]
    selected_candidate_id = selected_parameters["candidate_id"]
    model_rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        metadata = _fit_global(
            xgb=xgb,
            config=config,
            datasets=datasets,
            target_transform=target_transform,
            output_directory=output_directory,
            seed=seed,
            candidate_id=None,
            parameter_overrides=selected_params,
            resume=args.resume,
        )
        model_rows.append(
            {
                "seed": seed,
                "selected_candidate_id": selected_candidate_id,
                "best_iteration": metadata["best_iteration"],
                "best_validation_masked_rmse": metadata[
                    "best_validation_masked_rmse"
                ],
                "trained_rounds": metadata["trained_rounds"],
                "train_valid_labels": metadata["train_valid_labels"],
                "validation_valid_labels": metadata[
                    "validation_valid_labels"
                ],
                "duration_seconds": metadata["duration_seconds"],
            }
            )
    _write_csv(output_directory / "seed_models.csv", model_rows)

    total_rows = _evaluate(
        xgb=xgb,
        config=config,
        datasets=datasets,
        target_transform=target_transform,
        ticker_names=ticker_names,
        output_directory=output_directory,
        seeds=args.seeds,
    )
    _write_json(
        output_directory / "metadata.json",
        {
            "market": "id",
            "universe": "id_100",
            "target": "cumulative_log_return",
            "context_length": int(config["data"]["context_length"]),
            "prediction_horizons": list(
                range(1, int(config["data"]["max_horizon"]) + 1)
            ),
            "seeds": args.seeds,
            "method": "xgboost_global_full_panel_lowrank_multioutput_tree",
            "input_representation": (
                "flattened context x all tickers x normalized features, "
                "plus all context asset-validity flags"
            ),
            "input_feature_width": int(datasets["train"].features.shape[1]),
            "output_shape_per_global_model": [
                int(config["data"]["max_assets"]),
                int(config["data"]["max_horizon"])
            ],
            "xgboost_output_components": target_transform.component_count,
            "target_pca_explained_variance_ratio": (
                target_transform.explained_variance_ratio
            ),
            "target_pca_fitted_on": "train split only",
            "final_model_count": len(args.seeds),
            "training_config": config["xgboost"],
            "training_matrix": PANEL_TRAINING_MATRIX,
            "selected_hyperparameters": selected_parameters,
            "selected_models_by_seed": model_rows,
            "origin_counts": {
                name: dataset.origin_count for name, dataset in datasets.items()
            },
            "total_metric_rows": len(total_rows),
        },
    )
    _write_json(
        manifest_path,
        {
            "result_tag": result_tag,
            "status": "complete",
            "run_signature": run_signature,
        },
    )
    if not args.no_archive:
        _archive_results(output_directory, zip_path, result_tag)
        print(f"ZIP ready: {zip_path}", flush=True)
        print(f"ZIP size: {zip_path.stat().st_size / (1024**3):.2f} GB", flush=True)
    print(f"Results: {output_directory}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
