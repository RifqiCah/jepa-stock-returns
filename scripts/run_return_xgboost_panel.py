"""Train full-panel multi-output XGBoost cumulative-return forecasts for ID-100."""

from __future__ import annotations

import argparse
import gc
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
    PanelReturnSplit,
    build_panel_return_matrix,
    masked_rmse,
    masked_squared_error_gradients,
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
    if (
        xgboost_config.get("objective") != "reg:squarederror"
        or xgboost_config.get("tree_method") != "hist"
        or xgboost_config.get("multi_strategy") != "multi_output_tree"
        or int(xgboost_config.get("n_estimators", 0)) <= 0
        or int(xgboost_config.get("early_stopping_rounds", 0)) <= 0
        or int(xgboost_config.get("n_jobs", 0)) <= 0
    ):
        raise ValueError("Invalid multi-output XGBoost training configuration.")

    tuning = config.get("tuning", {})
    ticker_indices = [
        int(value) for value in tuning.get("representative_ticker_indices", [])
    ]
    candidates = tuning.get("candidates", [])
    candidate_ids = [
        candidate.get("id") for candidate in candidates if isinstance(candidate, dict)
    ]
    if (
        not ticker_indices
        or any(index < 0 or index >= 100 for index in ticker_indices)
        or len(set(ticker_indices)) != len(ticker_indices)
        or not candidates
        or len(candidate_ids) != len(candidates)
        or any(not candidate_id for candidate_id in candidate_ids)
        or len(set(candidate_ids)) != len(candidate_ids)
    ):
        raise ValueError(
            "Tuning must define unique representative ticker indices and candidate IDs."
        )
    for candidate in candidates:
        if (
            int(candidate.get("max_depth", 0)) <= 0
            or float(candidate.get("learning_rate", 0.0)) <= 0
        ):
            raise ValueError(f"Invalid XGBoost tuning candidate: {candidate}")
    return config


def _load_datasets(
    config: dict[str, Any],
) -> dict[str, PanelReturnSplit]:
    data = config["data"]
    dataset_dir = _resolve_path(data["zarr_path"]).parent
    datasets: dict[str, PanelReturnSplit] = {}
    for split_name in ("train", "validation", "test"):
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
    ticker_names: list[str],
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
    if len(ticker_names) != int(data["max_assets"]):
        raise ValueError("Ticker count does not match the configured asset count.")
    for ticker_index in config["tuning"]["representative_ticker_indices"]:
        for split_name, dataset in datasets.items():
            if not dataset.target_mask[:, ticker_index, :].any():
                raise ValueError(
                    f"No valid {split_name} labels for ticker "
                    f"{ticker_names[ticker_index]}."
                )

    memory_gib = sum(
        dataset.features.nbytes
        + dataset.targets.nbytes
        + dataset.target_mask.nbytes
        for dataset in datasets.values()
    ) / (1024**3)
    print(
        "Full-panel XGBoost preflight passed: "
        f"feature_width={expected_width}, "
        f"origins(train/validation/test)="
        f"{datasets['train'].origin_count}/"
        f"{datasets['validation'].origin_count}/"
        f"{datasets['test'].origin_count}, "
        f"loaded_array_memory={memory_gib:.2f} GiB, "
        f"tuning_tickers={len(config['tuning']['representative_ticker_indices'])}.",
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
    ticker_index: int,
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
    else:
        model_directory = output_directory / "models" / f"seed_{seed}"
        history_directory = output_directory / "validation_history" / f"seed_{seed}"
    stem = f"ticker_{ticker_index:03d}"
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
    settings.update(
        {
            "seed": seed,
            "num_target": int(config["data"]["max_horizon"]),
            "nthread": int(config["xgboost"]["n_jobs"]),
            "disable_default_eval_metric": 1,
        }
    )
    return settings


def _fit_ticker(
    *,
    xgb: Any,
    config: dict[str, Any],
    datasets: dict[str, PanelReturnSplit],
    output_directory: Path,
    ticker_index: int,
    ticker_name: str,
    seed: int,
    candidate_id: str | None,
    parameter_overrides: dict[str, Any] | None,
    resume: bool,
) -> dict[str, Any]:
    model_path, metadata_path, history_path = _model_paths(
        output_directory,
        ticker_index=ticker_index,
        candidate_id=candidate_id,
        seed=seed,
    )
    params = _training_params(
        config, seed=seed, parameter_overrides=parameter_overrides
    )
    expected = {
        "seed": seed,
        "ticker_index": ticker_index,
        "ticker": ticker_name,
        "candidate_id": candidate_id,
        "params": params,
    }
    fit_label = (
        f"seed={seed}, ticker={ticker_name}"
        if candidate_id is None
        else f"candidate={candidate_id}, ticker={ticker_name}"
    )
    if model_path.exists() or metadata_path.exists() or history_path.exists():
        if not resume:
            raise FileExistsError(
                f"Model artifact already exists; use --resume: {model_path}"
            )
        if not all(path.is_file() for path in (model_path, metadata_path, history_path)):
            raise FileNotFoundError(
                f"Partial model artifacts cannot be resumed safely: {model_path}"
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
    train_target = train.targets[:, ticker_index, :]
    train_mask = train.target_mask[:, ticker_index, :]
    validation_target = validation.targets[:, ticker_index, :]
    validation_mask = validation.target_mask[:, ticker_index, :]
    if not train_mask.any() or not validation_mask.any():
        raise ValueError(f"Insufficient valid labels for {fit_label}.")

    train_labels = np.where(train_mask, train_target, 0.0).astype(
        np.float32, copy=False
    )
    validation_labels = np.where(
        validation_mask, validation_target, 0.0
    ).astype(np.float32, copy=False)
    train_matrix = xgb.DMatrix(train.features, label=train_labels)
    validation_matrix = xgb.DMatrix(
        validation.features, label=validation_labels
    )

    def objective(prediction: np.ndarray, _matrix: Any) -> tuple[np.ndarray, np.ndarray]:
        predictions = np.asarray(prediction, dtype=np.float32).reshape(
            train_target.shape
        )
        return masked_squared_error_gradients(
            predictions, train_target, train_mask
        )

    def validation_metric(
        prediction: np.ndarray, _matrix: Any
    ) -> tuple[str, float]:
        predictions = np.asarray(prediction, dtype=np.float32).reshape(
            validation_target.shape
        )
        return (
            "masked_rmse",
            masked_rmse(predictions, validation_target, validation_mask),
        )

    print(
        f"Training {fit_label}: origins={train.origin_count}, "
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
        obj=objective,
        custom_metric=validation_metric,
        early_stopping_rounds=int(
            config["xgboost"]["early_stopping_rounds"]
        ),
        evals_result=evaluation_history,
        verbose_eval=100,
    )
    duration_seconds = time.monotonic() - started

    model_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(model_path)
    history = [
        {"round": round_index + 1, "validation_masked_rmse": value}
        for round_index, value in enumerate(
            evaluation_history["validation"]["masked_rmse"]
        )
    ]
    _write_csv(history_path, history)
    best_iteration = int(booster.best_iteration)
    metadata = {
        **expected,
        "best_iteration": best_iteration,
        "best_validation_masked_rmse": float(
            evaluation_history["validation"]["masked_rmse"][best_iteration]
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
        f"{metadata['best_validation_masked_rmse']:.8f}, "
        f"duration={duration_seconds:.1f}s.",
        flush=True,
    )
    return metadata


def _run_tuning(
    *,
    xgb: Any,
    config: dict[str, Any],
    datasets: dict[str, PanelReturnSplit],
    ticker_names: list[str],
    output_directory: Path,
    resume: bool,
) -> dict[str, Any]:
    tuning = config["tuning"]
    tuning_seed = int(tuning["seed"])
    ticker_indices = [
        int(value) for value in tuning["representative_ticker_indices"]
    ]
    detailed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    validation = datasets["validation"]

    for candidate in tuning["candidates"]:
        candidate_id = str(candidate["id"])
        candidate_params = {
            key: value for key, value in candidate.items() if key != "id"
        }
        squared_error_sum = 0.0
        valid_count = 0
        for ticker_index in ticker_indices:
            metadata = _fit_ticker(
                xgb=xgb,
                config=config,
                datasets=datasets,
                output_directory=output_directory,
                ticker_index=ticker_index,
                ticker_name=ticker_names[ticker_index],
                seed=tuning_seed,
                candidate_id=candidate_id,
                parameter_overrides=candidate_params,
                resume=resume,
            )
            model_path, _, _ = _model_paths(
                output_directory,
                ticker_index=ticker_index,
                candidate_id=candidate_id,
                seed=tuning_seed,
            )
            booster = xgb.Booster()
            booster.load_model(model_path)
            validation_matrix = xgb.DMatrix(validation.features)
            prediction = np.asarray(
                booster.predict(
                    validation_matrix,
                    iteration_range=(0, int(metadata["best_iteration"]) + 1),
                ),
                dtype=np.float32,
            )
            target = validation.targets[:, ticker_index, :]
            mask = validation.target_mask[:, ticker_index, :]
            if prediction.shape != target.shape:
                raise ValueError(
                    f"Expected multi-output predictions shaped {target.shape}, "
                    f"got {prediction.shape}."
                )
            errors = prediction[mask] - target[mask]
            ticker_squared_error = float(np.square(errors).sum())
            ticker_valid_count = int(mask.sum())
            squared_error_sum += ticker_squared_error
            valid_count += ticker_valid_count
            detailed_rows.append(
                {
                    "candidate_id": candidate_id,
                    "max_depth": candidate_params["max_depth"],
                    "learning_rate": candidate_params["learning_rate"],
                    "ticker_index": ticker_index,
                    "ticker": ticker_names[ticker_index],
                    "validation_masked_rmse": float(
                        np.sqrt(ticker_squared_error / ticker_valid_count)
                    ),
                    "validation_valid_labels": ticker_valid_count,
                    "best_iteration": metadata["best_iteration"],
                }
            )
            del booster, validation_matrix
            gc.collect()

        summary_rows.append(
            {
                "candidate_id": candidate_id,
                "max_depth": candidate_params["max_depth"],
                "learning_rate": candidate_params["learning_rate"],
                "pooled_validation_masked_rmse": float(
                    np.sqrt(squared_error_sum / valid_count)
                ),
                "pooled_validation_valid_labels": valid_count,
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
        "representative_ticker_indices": ticker_indices,
        "representative_tickers": [
            ticker_names[index] for index in ticker_indices
        ],
        "test_used_for_selection": False,
    }
    tuning_directory = output_directory / "tuning"
    _write_csv(tuning_directory / "hyperparameter_search.csv", detailed_rows)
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
    ticker_names: list[str],
) -> None:
    pilot_config = dict(config)
    pilot_config["xgboost"] = dict(config["xgboost"])
    pilot_config["xgboost"].update(
        {
            "n_estimators": 5,
            "early_stopping_rounds": 2,
            "max_depth": min(2, int(config["xgboost"]["max_depth"])),
        }
    )
    ticker_index = int(
        config["tuning"]["representative_ticker_indices"][0]
    )
    pilot_datasets = {
        "train": _pilot_split(datasets["train"], max_origins=256),
        "validation": _pilot_split(datasets["validation"], max_origins=64),
    }
    with tempfile.TemporaryDirectory(prefix="xgboost_panel_pilot_") as folder:
        _fit_ticker(
            xgb=xgb,
            config=pilot_config,
            datasets=pilot_datasets,
            output_directory=Path(folder),
            ticker_index=ticker_index,
            ticker_name=ticker_names[ticker_index],
            seed=int(config["tuning"]["seed"]),
            candidate_id="pilot",
            parameter_overrides=None,
            resume=False,
        )
    print(
        "Full-panel multi-output pilot passed. It trained only on sampled "
        "train/validation origins; test labels were not used for training or "
        "selection, and no persistent run artifacts were kept.",
        flush=True,
    )


def _collect_seed_predictions(
    *,
    xgb: Any,
    output_directory: Path,
    datasets: dict[str, PanelReturnSplit],
    ticker_names: list[str],
    seed: int,
) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    for split_name, dataset in datasets.items():
        prediction_panel = np.zeros_like(dataset.targets, dtype=np.float32)
        matrix = xgb.DMatrix(dataset.features)
        for ticker_index, ticker_name in enumerate(ticker_names):
            model_path, metadata_path, _ = _model_paths(
                output_directory,
                ticker_index=ticker_index,
                candidate_id=None,
                seed=seed,
            )
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            booster = xgb.Booster()
            booster.load_model(model_path)
            ticker_predictions = np.asarray(
                booster.predict(
                    matrix,
                    iteration_range=(0, int(metadata["best_iteration"]) + 1),
                ),
                dtype=np.float32,
            )
            if ticker_predictions.shape != (
                dataset.origin_count,
                dataset.horizon_count,
            ):
                raise ValueError(
                    f"Invalid multi-output shape for ticker {ticker_name}: "
                    f"{ticker_predictions.shape}."
                )
            if not np.isfinite(ticker_predictions).all():
                raise ValueError(
                    f"Non-finite predictions for ticker {ticker_name}."
                )
            prediction_panel[:, ticker_index, :] = ticker_predictions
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
            ticker_names=ticker_names,
            seed=seed,
        )
        for split_name, dataset in datasets.items():
            _append_evaluation_rows(
                split_name=split_name,
                seed_label=str(seed),
                predictor_name="xgboost_multioutput_panel",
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
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Smoke-test one ticker with sampled origins and temporary artifacts.",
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
    if (args.preflight or args.pilot) and (
        args.resume or args.output_directory or args.no_archive
    ):
        parser.error("--preflight/--pilot cannot be combined with output/resume options.")
    if args.preflight and args.pilot:
        parser.error("--preflight and --pilot are separate checks.")

    config = _read_config(_resolve_path(args.config))
    datasets = _load_datasets(config)
    dataset_dir = _resolve_path(config["data"]["zarr_path"]).parent
    ticker_names = json.loads(
        (dataset_dir / "tickers.json").read_text(encoding="utf-8")
    )
    _preflight(config, datasets, ticker_names)
    if args.preflight:
        return 0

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
    if args.pilot:
        _run_pilot(
            xgb=xgb,
            config=config,
            datasets=datasets,
            ticker_names=ticker_names,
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
    run_signature = {"config": config, "seeds": args.seeds}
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

    tuning_fit_count = (
        len(config["tuning"]["candidates"])
        * len(config["tuning"]["representative_ticker_indices"])
    )
    final_fit_count = len(args.seeds) * int(config["data"]["max_assets"])
    print(f"Output directory: {output_directory}", flush=True)
    print(
        f"Starting {tuning_fit_count + final_fit_count} model fits: "
        f"{tuning_fit_count} validation-tuning fits and "
        f"{final_fit_count} final ticker models.",
        flush=True,
    )
    selected_parameters = _run_tuning(
        xgb=xgb,
        config=config,
        datasets=datasets,
        ticker_names=ticker_names,
        output_directory=output_directory,
        resume=args.resume,
    )
    selected_params = selected_parameters["selected_params"]
    selected_candidate_id = selected_parameters["candidate_id"]
    model_rows: list[dict[str, Any]] = []
    for seed in args.seeds:
        for ticker_index, ticker_name in enumerate(ticker_names):
            metadata = _fit_ticker(
                xgb=xgb,
                config=config,
                datasets=datasets,
                output_directory=output_directory,
                ticker_index=ticker_index,
                ticker_name=ticker_name,
                seed=seed,
                candidate_id=None,
                parameter_overrides=selected_params,
                resume=args.resume,
            )
            model_rows.append(
                {
                    "seed": seed,
                    "ticker_index": ticker_index,
                    "ticker": ticker_name,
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
    _write_csv(output_directory / "ticker_models.csv", model_rows)

    total_rows = _evaluate(
        xgb=xgb,
        config=config,
        datasets=datasets,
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
            "method": "xgboost_full_panel_multioutput_tree_per_ticker",
            "input_representation": (
                "flattened context x all tickers x normalized features, "
                "plus all context asset-validity flags"
            ),
            "input_feature_width": int(datasets["train"].features.shape[1]),
            "output_shape_per_ticker_model": [
                int(config["data"]["max_horizon"])
            ],
            "training_config": config["xgboost"],
            "selected_hyperparameters": selected_parameters,
            "selected_models_by_seed_and_ticker": model_rows,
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
