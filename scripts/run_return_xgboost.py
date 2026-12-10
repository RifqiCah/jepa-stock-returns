"""Train direct XGBoost cumulative-return forecasts for ID-100."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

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
from jepa_skripsi.downstream.xgboost_return import (  # noqa: E402
    ReturnTabularSplit,
    build_return_matrix,
    predict_return_horizon,
    pooled_rmse,
)


def _resolve_path(path: str | Path) -> Path:
    result = Path(path)
    if not result.is_absolute():
        result = PROJECT_ROOT / result
    return result.resolve()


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
            "XGBoost return config must target ID-100 cumulative log-return "
            "with context 21 and horizons H1-H100."
        )
    settings = config.get("xgboost", {})
    if (
        settings.get("objective") != "reg:squarederror"
        or settings.get("eval_metric") != "rmse"
        or int(settings.get("n_estimators", 0)) <= 0
        or int(settings.get("early_stopping_rounds", 0)) <= 0
        or int(settings.get("n_jobs", 0)) <= 0
    ):
        raise ValueError("Invalid XGBoost objective, rounds, patience, or n_jobs.")
    tuning = config.get("tuning", {})
    tuning_horizons = [int(value) for value in tuning.get("horizons", [])]
    candidates = tuning.get("candidates", [])
    candidate_ids = [
        candidate.get("id") for candidate in candidates if isinstance(candidate, dict)
    ]
    if (
        not tuning_horizons
        or any(horizon < 1 or horizon > 100 for horizon in tuning_horizons)
        or len(set(tuning_horizons)) != len(tuning_horizons)
        or not candidates
        or len(candidate_ids) != len(candidates)
        or any(not candidate_id for candidate_id in candidate_ids)
        or len(set(candidate_ids)) != len(candidate_ids)
    ):
        raise ValueError("Tuning must define unique IDs and valid representative horizons.")
    for candidate in candidates:
        if (
            int(candidate.get("max_depth", 0)) <= 0
            or float(candidate.get("learning_rate", 0.0)) <= 0
        ):
            raise ValueError(f"Invalid XGBoost tuning candidate: {candidate}")
    return config


def _load_datasets(
    config: dict[str, Any],
) -> dict[str, ReturnTabularSplit]:
    data = config["data"]
    dataset_dir = _resolve_path(data["zarr_path"]).parent
    result = {}
    for split_name in ("train", "validation", "test"):
        print(f"Preparing {split_name} XGBoost matrix...", flush=True)
        dataset = load_forecast_window_dataset(
            dataset_dir,
            split_name,
            int(data["context_length"]),
            max_horizon=int(data["max_horizon"]),
        )
        result[split_name] = build_return_matrix(
            dataset, ticker_count=int(data["max_assets"])
        )
        if result[split_name].horizon_count != int(data["max_horizon"]):
            raise ValueError(f"{split_name} target horizon count is incorrect.")
        print(
            f"Prepared {split_name}: {result[split_name].origin_count} origins, "
            f"{int(result[split_name].target_mask.sum())} valid target labels.",
            flush=True,
        )
    return result


def _preflight(
    config: dict[str, Any],
    datasets: dict[str, ReturnTabularSplit],
    horizons: list[int],
) -> None:
    feature_width = (
        int(config["data"]["context_length"])
        * int(config["data"]["feature_count"])
        + int(config["data"]["context_length"])
        + int(config["data"]["max_assets"])
    )
    if any(
        dataset.features.shape[1] != feature_width
        for dataset in datasets.values()
    ):
        raise ValueError(
            f"Feature width does not match the configured value {feature_width}."
        )
    for horizon in horizons:
        index = horizon - 1
        for split_name, dataset in datasets.items():
            count = int(dataset.target_mask[:, index].sum())
            if count == 0:
                raise ValueError(
                    f"No valid {split_name} targets for horizon H{horizon}."
                )
    print(
        "XGBoost return preflight passed: "
        f"feature_width={feature_width}, horizons={len(horizons)}, "
        + ", ".join(
            f"{name}={dataset.origin_count} origins"
            for name, dataset in datasets.items()
        ),
        flush=True,
    )
    for split_name, dataset in datasets.items():
        counts = dataset.target_mask.sum(axis=0)
        print(
            f"{split_name} valid labels per horizon: "
            f"min={int(counts.min())}, max={int(counts.max())}",
            flush=True,
        )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary_path.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _settings_for_training(
    config: dict[str, Any],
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
            "tree_method": "hist",
            "nthread": int(config["xgboost"]["n_jobs"]),
        }
    )
    return settings


def _model_paths(
    output_directory: Path, seed: int, horizon: int
) -> tuple[Path, Path, Path]:
    seed_directory = output_directory / "models" / f"seed_{seed}"
    stem = f"horizon_{horizon:03d}"
    return (
        seed_directory / f"{stem}.json",
        seed_directory / f"{stem}.metadata.json",
        output_directory / "validation_history" / f"seed_{seed}_{stem}.csv",
    )


def _tuning_model_paths(
    output_directory: Path, candidate_id: str, horizon: int
) -> tuple[Path, Path, Path]:
    candidate_directory = output_directory / "tuning" / "models" / candidate_id
    stem = f"horizon_{horizon:03d}"
    return (
        candidate_directory / f"{stem}.json",
        candidate_directory / f"{stem}.metadata.json",
        output_directory
        / "tuning"
        / "validation_history"
        / candidate_id
        / f"{stem}.csv",
    )


def _fit_horizon(
    *,
    xgb: Any,
    config: dict[str, Any],
    datasets: dict[str, ReturnTabularSplit],
    output_directory: Path,
    seed: int,
    horizon: int,
    resume: bool,
    parameter_overrides: dict[str, Any] | None = None,
    candidate_id: str | None = None,
    artifact_paths: tuple[Path, Path, Path] | None = None,
) -> dict[str, Any]:
    model_path, metadata_path, history_path = artifact_paths or _model_paths(
        output_directory, seed, horizon
    )
    settings = _settings_for_training(config, seed, parameter_overrides)
    expected = {
        "seed": seed,
        "horizon": horizon,
        "params": settings,
        "candidate_id": candidate_id,
    }
    fit_label = candidate_id if candidate_id is not None else f"seed={seed}"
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
        print(
            f"Skipping completed {fit_label}, H{horizon}.",
            flush=True,
        )
        return metadata

    train = datasets["train"]
    validation = datasets["validation"]
    horizon_index = horizon - 1
    train_mask = train.target_mask[:, horizon_index]
    validation_mask = validation.target_mask[:, horizon_index]
    train_count = int(train_mask.sum())
    validation_count = int(validation_mask.sum())
    if not train_count or not validation_count:
        raise ValueError(
            f"Insufficient valid rows for seed={seed}, horizon H{horizon}."
        )

    print(
        f"Training {fit_label}, H{horizon}: "
        f"train_rows={train_count}, validation_rows={validation_count}.",
        flush=True,
    )
    train_matrix = xgb.DMatrix(
        train.features[train_mask], label=train.targets[train_mask, horizon_index]
    )
    validation_matrix = xgb.DMatrix(
        validation.features[validation_mask],
        label=validation.targets[validation_mask, horizon_index],
    )
    evaluation_history: dict[str, dict[str, list[float]]] = {}
    started = time.monotonic()
    model = xgb.train(
        settings,
        train_matrix,
        num_boost_round=int(config["xgboost"]["n_estimators"]),
        evals=[(validation_matrix, "validation")],
        early_stopping_rounds=int(config["xgboost"]["early_stopping_rounds"]),
        evals_result=evaluation_history,
        verbose_eval=100,
    )
    duration_seconds = time.monotonic() - started

    model_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    validation_history = [
        {"round": round_index + 1, "validation_rmse": value}
        for round_index, value in enumerate(
            evaluation_history["validation"]["rmse"]
        )
    ]
    _write_csv(history_path, validation_history)
    metadata = {
        **expected,
        "best_iteration": int(model.best_iteration),
        "best_validation_rmse": float(model.best_score),
        "trained_rounds": len(validation_history),
        "train_rows": train_count,
        "validation_rows": validation_count,
        "duration_seconds": duration_seconds,
        "xgboost_version": xgb.__version__,
    }
    _write_json(metadata_path, metadata)
    del train_matrix, validation_matrix, model
    gc.collect()
    print(
        f"Finished {fit_label}, H{horizon}: "
        f"best_iteration={metadata['best_iteration']}, "
        f"validation_RMSE={metadata['best_validation_rmse']:.8f}, "
        f"duration={duration_seconds:.1f}s.",
        flush=True,
    )
    return metadata


def _run_hyperparameter_tuning(
    *,
    xgb: Any,
    config: dict[str, Any],
    datasets: dict[str, ReturnTabularSplit],
    output_directory: Path,
    resume: bool,
) -> dict[str, Any]:
    tuning = config["tuning"]
    tuning_seed = int(tuning["seed"])
    representative_horizons = [int(value) for value in tuning["horizons"]]
    validation = datasets["validation"]
    detailed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for candidate in tuning["candidates"]:
        candidate_id = str(candidate["id"])
        candidate_params = {
            key: value for key, value in candidate.items() if key != "id"
        }
        squared_error_sum = 0.0
        valid_count = 0
        for horizon in representative_horizons:
            metadata = _fit_horizon(
                xgb=xgb,
                config=config,
                datasets=datasets,
                output_directory=output_directory,
                seed=tuning_seed,
                horizon=horizon,
                resume=resume,
                parameter_overrides=candidate_params,
                candidate_id=candidate_id,
                artifact_paths=_tuning_model_paths(
                    output_directory, candidate_id, horizon
                ),
            )
            model_path, _, _ = _tuning_model_paths(
                output_directory, candidate_id, horizon
            )
            booster = xgb.Booster()
            booster.load_model(model_path)
            predictor = _BestIterationModel(
                booster, int(metadata["best_iteration"])
            )
            horizon_index = horizon - 1
            predictions = predict_return_horizon(
                predictor,
                validation,
                horizon_index=horizon_index,
                xgboost_module=xgb,
            ).reshape(-1)
            valid = validation.target_mask[:, horizon_index]
            errors = (
                predictions[valid]
                - validation.targets[valid, horizon_index]
            )
            horizon_squared_error = float(np.square(errors).sum())
            horizon_count = int(valid.sum())
            squared_error_sum += horizon_squared_error
            valid_count += horizon_count
            detailed_rows.append(
                {
                    "candidate_id": candidate_id,
                    "max_depth": candidate_params["max_depth"],
                    "learning_rate": candidate_params["learning_rate"],
                    "horizon": horizon,
                    "validation_rmse": float(
                        np.sqrt(horizon_squared_error / horizon_count)
                    ),
                    "validation_rows": horizon_count,
                    "best_iteration": metadata["best_iteration"],
                }
            )
            del booster, predictor
            gc.collect()

        candidate_pooled_rmse = pooled_rmse(squared_error_sum, valid_count)
        summary_rows.append(
            {
                "candidate_id": candidate_id,
                "max_depth": candidate_params["max_depth"],
                "learning_rate": candidate_params["learning_rate"],
                "pooled_validation_rmse": candidate_pooled_rmse,
                "pooled_validation_rows": valid_count,
            }
        )

    summary_rows.sort(key=lambda row: row["pooled_validation_rmse"])
    selected = summary_rows[0]
    selected_candidate = next(
        candidate
        for candidate in tuning["candidates"]
        if candidate["id"] == selected["candidate_id"]
    )
    selected_params = {
        key: value for key, value in selected_candidate.items() if key != "id"
    }
    tuning_directory = output_directory / "tuning"
    _write_csv(tuning_directory / "hyperparameter_search.csv", detailed_rows)
    _write_csv(tuning_directory / "candidate_summary.csv", summary_rows)
    selected_result = {
        **selected,
        "selected_params": selected_params,
        "selection_metric": "pooled_validation_rmse",
        "tuning_seed": tuning_seed,
        "representative_horizons": representative_horizons,
        "test_used_for_selection": False,
    }
    _write_json(tuning_directory / "selected_parameters.json", selected_result)
    print(
        "Selected XGBoost parameters from validation: "
        f"{selected_candidate['id']} "
        f"(pooled validation RMSE={selected['pooled_validation_rmse']:.8f}).",
        flush=True,
    )
    return selected_result


class _BestIterationModel:
    def __init__(self, booster: Any, best_iteration: int) -> None:
        self.booster = booster
        self.best_iteration = best_iteration

    def predict(self, matrix: Any, *, iteration_range: tuple[int, int]) -> np.ndarray:
        return self.booster.predict(matrix, iteration_range=iteration_range)


def _collect_seed_predictions(
    *,
    xgb: Any,
    output_directory: Path,
    datasets: dict[str, ReturnTabularSplit],
    seed: int,
    horizons: list[int],
) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    for split_name, dataset in datasets.items():
        panel = np.zeros(
            (dataset.origin_count, dataset.ticker_count, dataset.horizon_count),
            dtype=np.float32,
        )
        predictions[split_name] = {
            "predictions": panel,
            "targets": dataset.targets.reshape(
                dataset.origin_count, dataset.ticker_count, dataset.horizon_count
            ),
            "target_mask": dataset.target_mask.reshape(
                dataset.origin_count, dataset.ticker_count, dataset.horizon_count
            ),
            "base_close": dataset.base_close,
            "future_close": dataset.future_close,
            "origin_dates": dataset.origin_dates,
        }
    for horizon in horizons:
        model_path, metadata_path, _ = _model_paths(
            output_directory, seed, horizon
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        booster = xgb.Booster()
        booster.load_model(model_path)
        predictor = _BestIterationModel(
            booster, int(metadata["best_iteration"])
        )
        for split_name, dataset in datasets.items():
            predictions[split_name]["predictions"][:, :, horizon - 1] = (
                predict_return_horizon(
                    predictor,
                    dataset,
                    horizon_index=horizon - 1,
                    xgboost_module=xgb,
                )
            )
    return predictions


def _append_evaluation_rows(
    *,
    split_name: str,
    seed_label: str,
    predictor_name: str,
    dataset: ReturnTabularSplit,
    predictions: dict[str, Any],
    horizons: list[int],
    volatility_groups: np.ndarray | None,
    return_rows: list[dict[str, Any]],
    return_total_rows: list[dict[str, Any]],
    price_rows: list[dict[str, Any]],
    price_total_rows: list[dict[str, Any]],
) -> None:
    selected_indices = np.asarray(horizons, dtype=np.int64) - 1
    run_name = "xgboost_return_id100"
    origin_count = dataset.origin_count

    return_metric_rows = calculate_metrics(
        predictions["targets"],
        predictions["predictions"],
        predictions["target_mask"],
        volatility_groups=volatility_groups,
    )
    for row in return_metric_rows:
        if row["horizon"] not in horizons:
            continue
        return_rows.append(
            {
                "run": run_name,
                "split": split_name,
                "seed": seed_label,
                "predictor": predictor_name,
                "origin_count": origin_count,
                **row,
            }
        )
    return_total_rows.append(
        {
            "run": run_name,
            "split": split_name,
            "seed": seed_label,
            "predictor": predictor_name,
            "origin_count": origin_count,
            **calculate_total_metrics(
                predictions["targets"][:, :, selected_indices],
                predictions["predictions"][:, :, selected_indices],
                predictions["target_mask"][:, :, selected_indices],
            ),
        }
    )

    price_forecasts = reconstruct_price_forecasts(predictions)
    price_metric_rows = calculate_metrics(
        price_forecasts["targets"],
        price_forecasts["predictions"],
        price_forecasts["target_mask"],
        volatility_groups=volatility_groups,
    )
    for row in price_metric_rows:
        if row["horizon"] not in horizons:
            continue
        price_rows.append(
            {
                "run": run_name,
                "split": split_name,
                "seed": seed_label,
                "predictor": predictor_name,
                "origin_count": origin_count,
                **row,
            }
        )
    price_total_rows.append(
        {
            "run": run_name,
            "split": split_name,
            "seed": seed_label,
            "predictor": predictor_name,
            "origin_count": origin_count,
            **calculate_total_metrics(
                price_forecasts["targets"][:, :, selected_indices],
                price_forecasts["predictions"][:, :, selected_indices],
                price_forecasts["target_mask"][:, :, selected_indices],
            ),
        }
    )


def _write_seed_summary(
    rows: list[dict[str, Any]],
    path: Path,
    *,
    group_fields: tuple[str, ...],
) -> None:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in group_fields)].append(row)

    summary_rows = []
    for key, group in sorted(grouped.items(), key=lambda item: str(item[0])):
        xgboost_rows = [row for row in group if row["seed"] != "baseline"]
        if xgboost_rows:
            maes = [float(row["mae"]) for row in xgboost_rows]
            rmses = [float(row["rmse"]) for row in xgboost_rows]
            n_seeds = len(xgboost_rows)
        else:
            maes = [float(row["mae"]) for row in group]
            rmses = [float(row["rmse"]) for row in group]
            n_seeds = 0
        summary = dict(zip(group_fields, key))
        summary.update(
            {
                "n_seeds": n_seeds,
                "mae_mean": statistics.mean(maes),
                "mae_std": (
                    statistics.stdev(maes) if n_seeds > 1 else ""
                ),
                "rmse_mean": statistics.mean(rmses),
                "rmse_std": (
                    statistics.stdev(rmses) if n_seeds > 1 else ""
                ),
            }
        )
        summary_rows.append(summary)
    _write_csv(path, summary_rows)


def _evaluate_and_save(
    *,
    xgb: Any,
    config: dict[str, Any],
    datasets: dict[str, ReturnTabularSplit],
    output_directory: Path,
    seeds: list[int],
    horizons: list[int],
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
        print(f"Evaluating XGBoost seed {seed}...", flush=True)
        split_predictions = _collect_seed_predictions(
            xgb=xgb,
            output_directory=output_directory,
            datasets=datasets,
            seed=seed,
            horizons=horizons,
        )
        for split_name, dataset in datasets.items():
            predictions = split_predictions[split_name]
            _append_evaluation_rows(
                split_name=split_name,
                seed_label=str(seed),
                predictor_name="xgboost",
                dataset=dataset,
                predictions=predictions,
                horizons=horizons,
                volatility_groups=volatility_groups,
                return_rows=return_rows,
                return_total_rows=return_total_rows,
                price_rows=price_rows,
                price_total_rows=price_total_rows,
            )

        if config["evaluation"].get("save_predictions", True):
            test_predictions = split_predictions["test"]
            selected_mask = test_predictions["target_mask"].copy()
            unselected = sorted(
                set(range(1, datasets["test"].horizon_count + 1))
                - set(horizons)
            )
            if unselected:
                selected_mask[:, :, np.asarray(unselected) - 1] = False
            artifact_predictions = dict(test_predictions)
            artifact_predictions["target_mask"] = selected_mask
            price_forecasts = reconstruct_price_forecasts(artifact_predictions)
            save_predictions(
                output_directory / f"predictions_seed_{seed}.npz",
                artifact_predictions,
                json.loads(
                    (
                        _resolve_path(config["data"]["zarr_path"]).parent
                        / "tickers.json"
                    ).read_text(encoding="utf-8")
                ),
                price_forecasts=price_forecasts,
                price_currency=config["data"]["price_currency"],
            )
        del split_predictions
        gc.collect()

    baseline_predictions: dict[str, dict[str, Any]] = {}
    for split_name, dataset in datasets.items():
        shape = (
            dataset.origin_count,
            dataset.ticker_count,
            dataset.horizon_count,
        )
        baseline_predictions[split_name] = {
            "predictions": np.zeros(shape, dtype=np.float32),
            "targets": dataset.targets.reshape(shape),
            "target_mask": dataset.target_mask.reshape(shape),
            "base_close": dataset.base_close,
            "future_close": dataset.future_close,
            "origin_dates": dataset.origin_dates,
        }
        _append_evaluation_rows(
            split_name=split_name,
            seed_label="baseline",
            predictor_name="zero_return_baseline",
            dataset=dataset,
            predictions=baseline_predictions[split_name],
            horizons=horizons,
            volatility_groups=volatility_groups,
            return_rows=return_rows,
            return_total_rows=return_total_rows,
            price_rows=price_rows,
            price_total_rows=price_total_rows,
        )

    _write_csv(output_directory / "split_metrics.csv", return_rows)
    _write_csv(output_directory / "split_total_metrics.csv", return_total_rows)
    _write_csv(output_directory / "split_price_metrics.csv", price_rows)
    _write_csv(output_directory / "split_price_total_metrics.csv", price_total_rows)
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
        "seed_horizon_summary.csv": (return_rows, ("split", "predictor", "group", "horizon")),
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


def _archive_results(output_directory: Path, zip_path: Path, result_tag: str) -> None:
    if zip_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ZIP: {zip_path}")
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for file_path in output_directory.rglob("*"):
            if file_path.is_file():
                archive_name = (
                    Path(result_tag) / file_path.relative_to(output_directory)
                )
                archive.write(file_path, archive_name.as_posix())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/downstream/forecast_id_xgboost.yaml",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 63, 73])
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=list(range(1, 101)),
        help="Directly fit selected horizons; defaults to all H1-H100.",
    )
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--preflight", action="store_true")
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
    if (
        not args.horizons
        or len(set(args.horizons)) != len(args.horizons)
        or any(horizon < 1 or horizon > 100 for horizon in args.horizons)
    ):
        parser.error("--horizons must contain unique values from 1 through 100.")
    if args.resume and not args.output_directory:
        parser.error("--resume requires --output-directory.")
    if args.preflight and (args.resume or args.output_directory or args.no_archive):
        parser.error("--preflight cannot be combined with output/resume options.")

    config_path = _resolve_path(args.config)
    config = _read_config(config_path)
    datasets = _load_datasets(config)
    required_horizons = sorted(
        set(args.horizons)
        | {int(value) for value in config["tuning"]["horizons"]}
    )
    _preflight(config, datasets, required_horizons)
    if args.preflight:
        return 0

    try:
        import xgboost as xgb
    except ImportError as error:
        raise RuntimeError(
            "XGBoost is required; install dependencies from requirements.txt."
        ) from error

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_tag = f"xgboost_return_id100_{timestamp}"
    if args.output_directory is None:
        output_directory = _resolve_path(config["output"]["directory"]) / result_tag
    else:
        output_directory = _resolve_path(args.output_directory)
        result_tag = output_directory.name
    zip_path = PROJECT_ROOT.parent / f"{result_tag}.zip"

    run_signature = {
        "config": config,
        "seeds": args.seeds,
        "horizons": args.horizons,
    }
    manifest_path = output_directory / "run_manifest.json"
    if args.resume:
        if not output_directory.is_dir() or not manifest_path.is_file():
            raise FileNotFoundError(
                "--resume requires an existing output directory with run_manifest.json."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("run_signature") != run_signature:
            raise ValueError(
                "Saved run configuration, seeds, or horizons do not match."
            )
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

    print(f"Output directory: {output_directory}", flush=True)
    tuning_fit_count = (
        len(config["tuning"]["candidates"])
        * len(config["tuning"]["horizons"])
    )
    final_fit_count = len(args.seeds) * len(args.horizons)
    print(
        f"Starting {tuning_fit_count + final_fit_count} model fits: "
        f"{tuning_fit_count} validation-tuning fits and "
        f"{final_fit_count} final fits.",
        flush=True,
    )
    selected_parameters = _run_hyperparameter_tuning(
        xgb=xgb,
        config=config,
        datasets=datasets,
        output_directory=output_directory,
        resume=args.resume,
    )
    selected_params = selected_parameters["selected_params"]
    selected_candidate_id = selected_parameters["candidate_id"]
    model_rows = []
    for seed in args.seeds:
        for horizon in args.horizons:
            metadata = _fit_horizon(
                xgb=xgb,
                config=config,
                datasets=datasets,
                output_directory=output_directory,
                seed=seed,
                horizon=horizon,
                resume=args.resume,
                parameter_overrides=selected_params,
                candidate_id=selected_candidate_id,
            )
            model_rows.append(
                {
                    "seed": seed,
                    "horizon": horizon,
                    "selected_candidate_id": selected_candidate_id,
                    "best_iteration": metadata["best_iteration"],
                    "best_validation_rmse": metadata["best_validation_rmse"],
                    "trained_rounds": metadata["trained_rounds"],
                    "train_rows": metadata["train_rows"],
                    "validation_rows": metadata["validation_rows"],
                    "duration_seconds": metadata["duration_seconds"],
                }
            )
    _write_csv(output_directory / "horizon_models.csv", model_rows)

    total_rows = _evaluate_and_save(
        xgb=xgb,
        config=config,
        datasets=datasets,
        output_directory=output_directory,
        seeds=args.seeds,
        horizons=args.horizons,
    )
    _write_json(
        output_directory / "metadata.json",
        {
            "market": "id",
            "universe": "id_100",
            "target": "cumulative_log_return",
            "context_length": int(config["data"]["context_length"]),
            "prediction_horizons": args.horizons,
            "seeds": args.seeds,
            "method": "xgboost_direct_per_horizon",
            "feature_representation": (
                "flattened 21x28 normalized historical features, 21 context "
                "validity flags, and 100 ticker one-hot columns"
            ),
            "feature_count": int(datasets["train"].features.shape[1]),
            "training_config": config["xgboost"],
            "selected_hyperparameters": selected_parameters,
            "selected_rounds_by_seed_and_horizon": model_rows,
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
