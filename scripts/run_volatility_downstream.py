"""Train and evaluate 21-day realized-volatility downstream experiments."""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
import zarr
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jepa_skripsi.downstream.model import MarketForecaster, build_market_backbone
from jepa_skripsi.downstream.training import select_training_indices, train_forecaster
from jepa_skripsi.downstream.volatility import (
    calculate_volatility_metrics,
    collect_volatility_predictions,
    load_volatility_window_dataset,
    save_volatility_predictions,
)

BACKBONES = ("jepa_us_100", "jepa_id_100", "jepa_us_200")
TRAINED_METHODS = (
    "frozen_backbone_probe",
    "full_finetune",
    "random_initialization",
)
METHODS = (*TRAINED_METHODS, "historical_volatility_baseline")
RANDOM_INITIALIZATION_ARCHITECTURE = "jepa_id_100"


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = _resolve_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {resolved}")
    return config


def _load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    resolved = _resolve_path(path)
    config = _load_yaml(resolved)
    required = (
        "data",
        "training_data",
        "pretraining",
        "experiments",
        "training",
        "model",
        "evaluation",
        "output",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing volatility configuration sections: {missing}")
    data = config["data"]
    if data.get("market") != "id" or data.get("price_currency") != "IDR":
        raise ValueError("Volatility forecasting target must be ID-100 in IDR.")
    if int(data.get("max_assets", 0)) != 100:
        raise ValueError("Volatility forecasting requires the ID-100 universe.")
    if data.get("target") != "forward_realized_volatility":
        raise ValueError("Target must be forward_realized_volatility.")
    if int(data.get("volatility_window", 0)) != 21:
        raise ValueError("This runner supports a 21-day volatility target.")
    if int(data.get("context_length", 0)) <= 0:
        raise ValueError("context_length must be positive.")
    if config["training_data"].get("keep_targets_within_split") is not True:
        raise ValueError("Volatility labels must remain within their temporal split.")
    if config["training_data"].get("fit_normalization_on") != "train":
        raise ValueError("Feature normalization must be based on the training split.")
    if config["training"]["loss"] != "masked_mse":
        raise ValueError("Only masked_mse is implemented for downstream training.")
    if config["training"]["optimizer"] != "adamw":
        raise ValueError("The downstream design requires AdamW.")
    if config["training"]["lr_schedule"] != "wsd":
        raise ValueError("The downstream design requires a WSD learning-rate schedule.")
    methods = set(config["experiments"])
    if not methods or not methods.issubset(METHODS):
        raise ValueError("experiments contains no methods or an unsupported method.")
    training = config["training"]
    if (
        int(training["epochs"]) <= 0
        or int(training["batch_size"]) <= 0
        or int(training["patience"]) <= 0
        or int(training.get("num_workers", 0)) < 0
        or int(training["warmup_epochs"]) + int(training["decay_epochs"])
        > int(training["epochs"])
    ):
        raise ValueError("Downstream training counts are invalid.")
    epsilon = float(config["evaluation"]["epsilon"])
    if epsilon <= 0:
        raise ValueError("evaluation.epsilon must be positive.")

    zarr_path = _resolve_path(data["zarr_path"])
    if not zarr_path.is_dir():
        raise FileNotFoundError(f"Processed Zarr dataset not found: {zarr_path}")
    data["zarr_path"] = str(zarr_path)
    for backbone in BACKBONES:
        pretrain_config = config["pretraining"]["configs"].get(backbone)
        checkpoint = config["pretraining"]["checkpoints"].get(backbone)
        if pretrain_config is None or checkpoint is None:
            raise ValueError(f"Missing pretraining config/checkpoint for {backbone}.")
        _load_yaml(pretrain_config)
    output_directory = _resolve_path(config["output"]["directory"])
    config["output"]["directory"] = str(output_directory)
    return config, resolved


def _make_dataset_cache(
    config: dict[str, Any],
) -> dict[str, Any]:
    dataset_dir = Path(config["data"]["zarr_path"]).parent
    cache: dict[str, Any] = {}
    context = int(config["data"]["context_length"])
    window = int(config["data"]["volatility_window"])
    epsilon = float(config["evaluation"]["epsilon"])
    for split in ("train", "validation", "test"):
        dataset = load_volatility_window_dataset(
            dataset_dir,
            split,
            context,
            window,
            epsilon,
        )
        sample = dataset[0]
        expected = (
            context,
            int(config["data"]["max_assets"]),
            int(config["data"]["feature_count"]),
        )
        if sample["features"].shape != expected:
            raise ValueError(
                f"{split} has feature shape {sample['features'].shape}, "
                f"expected {expected}."
            )
        target_shape = (int(config["data"]["max_assets"]), 1)
        if sample["targets"].shape != target_shape:
            raise ValueError(f"{split} has invalid volatility target shape.")
        cache[split] = dataset
    return cache


def _preflight(config: dict[str, Any]) -> None:
    data = config["data"]
    zarr_path = Path(data["zarr_path"])
    group = zarr.open_group(str(zarr_path), mode="r")
    expected_shape = (
        int(data["max_assets"]),
        int(data["feature_count"]),
    )
    if group["X"].shape[1:] != expected_shape:
        raise ValueError(
            f"Zarr has [N,F]={group['X'].shape[1:]}, expected {expected_shape}."
        )
    if "Close" not in group or "asset_valid" not in group:
        raise ValueError("Zarr must contain Close and asset_valid arrays.")
    dataset_dir = zarr_path.parent
    for filename in ("manifest.json", "dates.csv", "tickers.json"):
        if not (dataset_dir / filename).is_file():
            raise FileNotFoundError(f"Required dataset file missing: {dataset_dir / filename}")

    for backbone in BACKBONES:
        checkpoint = _resolve_path(config["pretraining"]["checkpoints"][backbone])
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Pretraining checkpoint not found: {checkpoint}")

    datasets = _make_dataset_cache(config)
    print(
        "Volatility preflight passed: "
        f"{group['X'].shape[1]} assets, {group['X'].shape[2]} features, "
        f"context={data['context_length']}, "
        f"future volatility window={data['volatility_window']}."
    )
    print(
        "Origins: "
        + ", ".join(f"{split}={len(dataset)}" for split, dataset in datasets.items())
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dataloader(
    dataset: Any,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def _load_tickers(dataset_dir: Path) -> list[str]:
    with (dataset_dir / "tickers.json").open(encoding="utf-8") as file:
        tickers = json.load(file)
    if not isinstance(tickers, list) or not all(
        isinstance(ticker, str) for ticker in tickers
    ):
        raise ValueError("tickers.json must contain a list of ticker strings.")
    return tickers


def _run_one(
    *,
    config: dict[str, Any],
    dataset_cache: dict[str, Any],
    backbone_name: str,
    method: str,
    device: torch.device,
    smoke: bool,
    tickers: list[str],
) -> None:
    seed = int(config["training"]["seed"])
    _set_seed(seed)
    training_config = dict(config["training"])
    train_dataset = dataset_cache["train"]
    validation_dataset = dataset_cache["validation"]
    test_dataset = dataset_cache["test"]
    context = int(config["data"]["context_length"])
    window = int(config["data"]["volatility_window"])
    universe = Path(config["data"]["zarr_path"]).parent.name
    display_backbone = (
        backbone_name if method in {"frozen_backbone_probe", "full_finetune"} else "none"
    )
    fraction_name = "na" if method == "historical_volatility_baseline" else "1"
    run_name = (
        f"{universe}_context_{context}_{display_backbone}_{method}_"
        f"labels_{fraction_name}"
    )
    run_dir = Path(config["output"]["directory"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        training_config.update(
            {
                "epochs": 1,
                "patience": 1,
                "batch_size": 2,
                "num_workers": 0,
                "warmup_epochs": 0,
                "decay_epochs": 0,
            }
        )
        train_dataset = Subset(train_dataset, range(min(2, len(train_dataset))))
        validation_dataset = Subset(
            validation_dataset, range(min(2, len(validation_dataset)))
        )
        test_dataset = Subset(test_dataset, range(min(2, len(test_dataset))))
    elif method in TRAINED_METHODS:
        train_indices = select_training_indices(
            len(train_dataset), 1.0, seed=seed
        )
        train_dataset = Subset(train_dataset, train_indices.tolist())

    metadata: dict[str, Any] = {
        "market": "id",
        "universe": universe,
        "target": "forward_realized_volatility",
        "volatility_window": window,
        "volatility_estimator": "sample_std_of_daily_log_returns_ddof_1",
        "annualized": False,
        "training_target_transform": "log(volatility + epsilon)",
        "epsilon": float(config["evaluation"]["epsilon"]),
        "context_length": context,
        "backbone": display_backbone,
        "method": method,
        "label_fraction": None if method == "historical_volatility_baseline" else 1.0,
        "seed": seed,
        "tickers": tickers,
        "data_config": config["data"],
        "model_config": config["model"],
        "evaluated_splits": ["train", "validation", "test"],
        "saved_prediction_splits": (
            ["test"] if config["evaluation"].get("save_predictions", True) else []
        ),
    }

    batch_size = int(training_config["batch_size"])
    num_workers = int(training_config.get("num_workers", 0))
    train_loader = _dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        seed=seed,
    )
    evaluation_loaders = {
        "train": _dataloader(
            train_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            seed=seed,
        ),
        "validation": _dataloader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            seed=seed,
        ),
        "test": _dataloader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            seed=seed,
        ),
    }

    model: MarketForecaster | None = None
    history: list[dict[str, float]] | None = None
    if method in TRAINED_METHODS:
        architecture = (
            RANDOM_INITIALIZATION_ARCHITECTURE
            if method == "random_initialization"
            else backbone_name
        )
        pretrain_config_path = config["pretraining"]["configs"][architecture]
        pretrain_config = _load_yaml(pretrain_config_path)
        checkpoint_path = None
        if method in {"frozen_backbone_probe", "full_finetune"}:
            checkpoint_path = _resolve_path(
                config["pretraining"]["checkpoints"][backbone_name]
            )
        metadata["pretraining_config"] = pretrain_config_path
        metadata["pretraining_checkpoint"] = (
            str(checkpoint_path) if checkpoint_path is not None else None
        )
        if method == "random_initialization":
            training_config["backbone_learning_rate"] = float(
                training_config["random_initialization_backbone_learning_rate"]
            )
        metadata["effective_training_config"] = training_config
        backbone = build_market_backbone(
            pretrain_config,
            checkpoint_path=checkpoint_path,
            checkpoint_state_keys=config["pretraining"]["checkpoint_state_keys"],
        )
        model = MarketForecaster(
            backbone,
            input_features=int(config["data"]["feature_count"]),
            num_assets=int(config["data"]["max_assets"]),
            horizons=1,
            ticker_embedding_dim=int(config["model"]["ticker_embedding_dim"]),
            head_dimensions=tuple(
                int(value)
                for value in config["model"]["regression_head_dimensions"]
            ),
            dropout=float(config["model"]["dropout"]),
            freeze_backbone=(method == "frozen_backbone_probe"),
        ).to(device)
        history = train_forecaster(
            model,
            train_loader,
            evaluation_loaders["validation"],
            training_config=training_config,
            device=device,
            checkpoint_path=run_dir / "best.pt",
            run_metadata=metadata,
        )
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    else:
        metadata["pretraining_config"] = None
        metadata["pretraining_checkpoint"] = None
        metadata["effective_training_config"] = None

    split_metric_rows: list[dict[str, Any]] = []
    split_total_rows: list[dict[str, Any]] = []
    test_predictions: dict[str, np.ndarray] | None = None
    for split, loader in evaluation_loaders.items():
        predictions = collect_volatility_predictions(
            model,
            loader,
            device,
            epsilon=float(config["evaluation"]["epsilon"]),
        )
        origin_count = int(predictions["predictions"].shape[0])
        model_name = (
            "historical_volatility_persistence"
            if method == "historical_volatility_baseline"
            else method
        )
        predictor_values = [(model_name, predictions["predictions"])]
        if method != "historical_volatility_baseline":
            predictor_values.append(
                (
                    "historical_volatility_persistence",
                    predictions["baseline_predictions"],
                )
            )
        for predictor, values in predictor_values:
            metrics = calculate_volatility_metrics(
                predictions["targets"], values, predictions["target_mask"]
            )
            row = {
                "run": run_name,
                "split": split,
                "predictor": predictor,
                "origin_count": origin_count,
                **metrics,
            }
            split_metric_rows.append(row)
            split_total_rows.append(row.copy())
            print(
                f"{run_name} | {split} | {predictor}: "
                f"volatility MAE={metrics['mae']:.8f}, "
                f"RMSE={metrics['rmse']:.8f}, n={metrics['n_valid']}",
                flush=True,
            )
        if split == "test":
            test_predictions = predictions

    if test_predictions is None:
        raise RuntimeError("Volatility evaluation did not produce test predictions.")
    split_metrics = pd.DataFrame(split_metric_rows)
    split_totals = pd.DataFrame(split_total_rows)
    split_metrics.to_csv(run_dir / "split_metrics.csv", index=False)
    split_totals.to_csv(run_dir / "split_total_metrics.csv", index=False)
    split_metrics[split_metrics["split"] == "test"].to_csv(
        run_dir / "metrics.csv", index=False
    )
    split_totals[split_totals["split"] == "test"].to_csv(
        run_dir / "total_metrics.csv", index=False
    )
    if config["evaluation"].get("save_predictions", True):
        save_volatility_predictions(
            run_dir / "predictions.npz",
            test_predictions,
            tickers,
            volatility_window=window,
        )
    (run_dir / "experiment_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"{run_name}: completed; results={run_dir}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    parser.add_argument(
        "--config",
        default="configs/downstream/volatility_id_100.yaml",
        help="Volatility downstream experiment YAML.",
    )
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Run a one-epoch CPU smoke test and a persistence baseline.",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Run selected volatility experiments.",
    )
    parser.add_argument("--backbone", choices=(*BACKBONES, "all"), default="all")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    config, _ = _load_config(args.config)
    if args.preflight:
        _preflight(config)
        return 0
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if args.smoke:
        device = torch.device("cpu")
        selected_methods = ["random_initialization", "historical_volatility_baseline"]
        selected_backbones = [RANDOM_INITIALIZATION_ARCHITECTURE]
    else:
        selected_methods = (
            list(config["experiments"])
            if args.method == "all"
            else [args.method]
        )
        selected_backbones = (
            list(BACKBONES) if args.backbone == "all" else [args.backbone]
        )
    dataset_cache = _make_dataset_cache(config)
    dataset_dir = Path(config["data"]["zarr_path"]).parent
    tickers = _load_tickers(dataset_dir)
    if len(tickers) != int(config["data"]["max_assets"]):
        raise ValueError("Ticker count does not match configured max_assets.")

    def run_selected_experiments() -> None:
        for method in selected_methods:
            if method == "historical_volatility_baseline":
                _run_one(
                    config=config,
                    dataset_cache=dataset_cache,
                    backbone_name="none",
                    method=method,
                    device=device,
                    smoke=args.smoke,
                    tickers=tickers,
                )
            elif method == "random_initialization":
                _run_one(
                    config=config,
                    dataset_cache=dataset_cache,
                    backbone_name="none",
                    method=method,
                    device=device,
                    smoke=args.smoke,
                    tickers=tickers,
                )
            else:
                for backbone_name in selected_backbones:
                    _run_one(
                        config=config,
                        dataset_cache=dataset_cache,
                        backbone_name=backbone_name,
                        method=method,
                        device=device,
                        smoke=args.smoke,
                        tickers=tickers,
                    )

    if args.smoke:
        with tempfile.TemporaryDirectory(
            prefix="jepa-volatility-smoke-"
        ) as temp_dir:
            config["output"]["directory"] = temp_dir
            run_selected_experiments()
    else:
        run_selected_experiments()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
