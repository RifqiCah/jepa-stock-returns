"""Train and evaluate one XGBoost model for 21-day realized volatility."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jepa_skripsi.downstream.volatility import (  # noqa: E402
    calculate_volatility_metrics,
    load_volatility_window_dataset,
    save_volatility_predictions,
)
from jepa_skripsi.downstream.xgboost_volatility import (  # noqa: E402
    build_training_matrix,
    collect_dataset_predictions,
)


class _BoosterPredictor:
    def __init__(self, booster: Any, xgboost_module: Any, iteration_end: int) -> None:
        self.booster = booster
        self.xgboost = xgboost_module
        self.iteration_end = iteration_end

    def predict(self, features: np.ndarray) -> np.ndarray:
        matrix = self.xgboost.DMatrix(features)
        return self.booster.predict(
            matrix, iteration_range=(0, self.iteration_end)
        )


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    data = config["data"]
    if (
        data.get("market") != "id"
        or int(data.get("max_assets", 0)) != 100
        or data.get("target") != "forward_realized_volatility"
        or int(data.get("context_length", 0)) != 21
        or int(data.get("volatility_window", 0)) != 21
    ):
        raise ValueError("XGBoost config must target ID-100 forward volatility-21.")
    if data.get("annualized") is not False:
        raise ValueError("This experiment reports non-annualized volatility.")
    return config


def _resolve_path(path: str | Path) -> Path:
    result = Path(path)
    if not result.is_absolute():
        result = PROJECT_ROOT / result
    return result.resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/downstream/volatility_id_100_xgboost.yaml",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        help="Fresh, isolated output directory. Must not already exist.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate the volatility splits and XGBoost feature shape without training.",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Do not create a standalone ZIP (for inclusion in a combined bundle).",
    )
    args = parser.parse_args()

    try:
        import xgboost as xgb
    except ImportError as error:
        raise RuntimeError(
            "XGBoost is required; install dependencies from requirements.txt."
        ) from error

    config_path = _resolve_path(args.config)
    config = _load_config(config_path)
    data = config["data"]
    dataset_dir = _resolve_path(data["zarr_path"]).parent
    epsilon = float(config["evaluation"]["epsilon"])
    context = int(data["context_length"])
    window = int(data["volatility_window"])
    datasets = {
        split: load_volatility_window_dataset(
            dataset_dir, split, context, window, epsilon
        )
        for split in ("train", "validation", "test")
    }
    with (dataset_dir / "tickers.json").open(encoding="utf-8") as file:
        tickers = json.load(file)
    ticker_count = int(data["max_assets"])
    if len(tickers) != ticker_count:
        raise ValueError("Ticker count does not match the configured ID-100 universe.")
    if args.preflight:
        feature_width = (
            context * int(data["feature_count"]) + context + ticker_count
        )
        print(
            "XGBoost preflight passed: "
            f"context={context}, feature_width={feature_width}, "
            + ", ".join(
                f"{split} origins={len(dataset)}"
                for split, dataset in datasets.items()
            ),
            flush=True,
        )
        return 0

    if args.output_directory is None:
        base_output = _resolve_path(config["output"]["directory"])
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_tag = f"xgboost_volatility21_{timestamp}"
        output_directory = base_output / result_tag
    else:
        output_directory = _resolve_path(args.output_directory)
        result_tag = output_directory.name
    zip_path = PROJECT_ROOT.parent / f"{result_tag}.zip"
    if not args.no_archive and zip_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ZIP: {zip_path}")
    output_directory.mkdir(parents=True, exist_ok=False)

    train_matrix, train_targets = build_training_matrix(
        datasets["train"], ticker_count=ticker_count, epsilon=epsilon
    )
    validation_matrix, validation_targets = build_training_matrix(
        datasets["validation"], ticker_count=ticker_count, epsilon=epsilon
    )
    settings = dict(config["xgboost"])
    seed = int(settings.pop("seed"))
    early_stopping_rounds = int(settings.pop("early_stopping_rounds"))
    n_estimators = int(settings.pop("n_estimators"))
    n_jobs = int(settings.pop("n_jobs"))
    settings["seed"] = seed
    settings["tree_method"] = "hist"
    settings["nthread"] = n_jobs
    train_matrix_xgb = xgb.DMatrix(train_matrix, label=train_targets)
    validation_matrix_xgb = xgb.DMatrix(
        validation_matrix, label=validation_targets
    )
    evaluation_history: dict[str, dict[str, list[float]]] = {}
    model = xgb.train(
        settings,
        train_matrix_xgb,
        num_boost_round=n_estimators,
        evals=[(validation_matrix_xgb, "validation")],
        early_stopping_rounds=early_stopping_rounds,
        evals_result=evaluation_history,
        verbose_eval=50,
    )
    model.save_model(output_directory / "xgboost_model.json")
    prediction_model = _BoosterPredictor(
        model, xgb, int(model.best_iteration) + 1
    )
    pd.DataFrame(evaluation_history["validation"]).to_csv(
        output_directory / "validation_history.csv", index=False
    )

    metric_rows: list[dict[str, Any]] = []
    total_rows: list[dict[str, Any]] = []
    test_predictions: dict[str, np.ndarray] | None = None
    for split, dataset in datasets.items():
        predictions = collect_dataset_predictions(
            prediction_model, dataset, ticker_count=ticker_count, epsilon=epsilon
        )
        origin_count = len(dataset)
        for predictor in ("xgboost", "historical_volatility_persistence"):
            values = (
                predictions["predictions"]
                if predictor == "xgboost"
                else predictions["baseline_predictions"]
            )
            metrics = calculate_volatility_metrics(
                predictions["targets"], values, predictions["target_mask"]
            )
            row = {
                "run": "xgboost_volatility21_id100",
                "split": split,
                "predictor": predictor,
                "origin_count": origin_count,
                **metrics,
            }
            metric_rows.append(row)
            total_rows.append(row.copy())
            print(
                f"{split} | {predictor}: volatility MAE={metrics['mae']:.8f}, "
                f"RMSE={metrics['rmse']:.8f}, n={metrics['n_valid']}",
                flush=True,
            )
        if split == "test":
            test_predictions = predictions

    if test_predictions is None:
        raise RuntimeError("XGBoost evaluation did not produce test predictions.")
    all_metrics = pd.DataFrame(metric_rows)
    all_totals = pd.DataFrame(total_rows)
    all_metrics.to_csv(output_directory / "split_metrics.csv", index=False)
    all_totals.to_csv(output_directory / "split_total_metrics.csv", index=False)
    all_metrics[all_metrics["split"] == "test"].to_csv(
        output_directory / "metrics.csv", index=False
    )
    all_totals[all_totals["split"] == "test"].to_csv(
        output_directory / "total_metrics.csv", index=False
    )
    if config["evaluation"].get("save_predictions", True):
        save_volatility_predictions(
            output_directory / "predictions.npz",
            test_predictions,
            tickers,
            volatility_window=window,
        )

    metadata = {
        "market": "id",
        "universe": "id_100",
        "target": "forward_realized_volatility",
        "volatility_window": window,
        "volatility_estimator": "sample_std_of_daily_log_returns_ddof_1",
        "annualized": False,
        "training_target_transform": "log(volatility + epsilon)",
        "epsilon": epsilon,
        "context_length": context,
        "method": "xgboost",
        "seed": seed,
        "best_iteration": int(model.best_iteration),
        "feature_representation": (
            "flattened 21x28 normalized historical features, 21 context validity "
            "flags, and 100 ticker one-hot columns; one row per valid ticker-origin"
        ),
        "feature_count": int(train_matrix.shape[1]),
        "training_config": config["xgboost"],
        "evaluated_splits": ["train", "validation", "test"],
        "tickers": tickers,
    }
    (output_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    effective_config = dict(config)
    effective_config["data"]["zarr_path"] = str(_resolve_path(data["zarr_path"]))
    (output_directory / "experiment_config.yaml").write_text(
        yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8"
    )
    print(f"XGBoost volatility results: {output_directory}", flush=True)
    if not args.no_archive:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
            for file_path in output_directory.rglob("*"):
                if file_path.is_file():
                    archive_name = (
                        Path("downstream")
                        / "volatility"
                        / "id_100"
                        / result_tag
                        / file_path.relative_to(output_directory)
                    )
                    archive.write(file_path, archive_name.as_posix())
        print(f"ZIP ready: {zip_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
