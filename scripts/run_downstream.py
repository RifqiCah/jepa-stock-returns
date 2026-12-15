"""Train and evaluate the downstream JEPA forecasting experiments."""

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

from jepa_skripsi.downstream.evaluation import (
    calculate_metrics,
    calculate_total_metrics,
    collect_predictions,
    reconstruct_price_forecasts,
    save_predictions,
    training_volatility_groups,
)
from jepa_skripsi.downstream.model import MarketForecaster, build_market_backbone
from jepa_skripsi.downstream.training import (
    select_training_indices,
    train_forecaster,
)
from jepa_skripsi.downstream.windows import load_forecast_window_dataset

BACKBONES = ("jepa_us_100", "jepa_id_100", "jepa_us_200")
METHODS = (
    "frozen_backbone_probe",
    "full_finetune",
    "random_initialization",
    "zero_return_baseline",
)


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
        raise ValueError(f"Missing downstream configuration sections: {missing}")
    market = config["data"].get("market")
    if market not in {"id", "us"}:
        raise ValueError("Downstream market must be 'id' or 'us'.")
    expected_currency = {"id": "IDR", "us": "USD"}[market]
    if config["data"].get("price_currency") != expected_currency:
        raise ValueError(
            f"Price currency for market {market!r} must be {expected_currency}."
        )
    if config["data"].get("target") != "cumulative_log_return":
        raise ValueError("Downstream target must be cumulative_log_return.")
    if config["training_data"]["keep_targets_within_split"] is not True:
        raise ValueError("Targets must remain entirely within their temporal split.")
    if config["training_data"]["fit_normalization_on"] != "train":
        raise ValueError("Feature normalization must be based on the training split.")

    zarr_path = _resolve_path(config["data"]["zarr_path"])
    config["data"]["zarr_path"] = str(zarr_path)
    if not zarr_path.is_dir():
        raise FileNotFoundError(f"Processed Zarr dataset not found: {zarr_path}")

    contexts = config["data"]["context_length_experiments"]
    if not contexts or any(int(length) <= 0 for length in contexts.values()):
        raise ValueError("At least one positive context length must be configured.")
    max_horizon = max(int(value) for value in config["data"]["prediction_horizons"])
    report_horizons = [int(value) for value in config["evaluation"]["report_horizons"]]
    if not report_horizons or any(
        horizon < 1 or horizon > max_horizon for horizon in report_horizons
    ):
        raise ValueError("Reported horizons must fall within the prediction range.")
    if config["training"]["loss"] != "masked_mse":
        raise ValueError("Only masked_mse is implemented for downstream training.")
    if config["training"]["optimizer"] != "adamw":
        raise ValueError("The downstream design requires AdamW.")
    if config["training"]["lr_schedule"] != "wsd":
        raise ValueError("The downstream design requires a WSD learning-rate schedule.")
    configured_methods = set(config["experiments"])
    if not configured_methods or not configured_methods.issubset(METHODS):
        raise ValueError("experiments contains no methods or an unsupported method.")
    fractions = [
        float(value) for value in config["evaluation"]["label_fractions"]
    ]
    if not fractions or any(value <= 0 or value > 1 for value in fractions):
        raise ValueError("Label fractions must be in the interval (0, 1].")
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

    for backbone in BACKBONES:
        config_path = config["pretraining"]["configs"].get(backbone)
        if config_path is None:
            raise ValueError(f"Missing pretraining config for {backbone}.")
        _load_yaml(config_path)
        if backbone not in config["pretraining"]["checkpoints"]:
            raise ValueError(f"Missing checkpoint path for {backbone}.")
    return config, resolved


def _make_dataset_cache(
    config: dict[str, Any], contexts: list[int]
) -> dict[tuple[int, str], Any]:
    dataset_dir = Path(config["data"]["zarr_path"]).parent
    horizon = max(int(value) for value in config["data"]["prediction_horizons"])
    cache = {}
    for context in contexts:
        for split in ("train", "validation", "test"):
            dataset = load_forecast_window_dataset(
                dataset_dir, split, context, max_horizon=horizon
            )
            sample = dataset[0]
            expected = (
                context,
                int(config["data"]["max_assets"]),
                int(config["data"]["feature_count"]),
            )
            if sample["features"].shape != expected:
                raise ValueError(
                    f"{split} context {context} has feature shape "
                    f"{sample['features'].shape}, expected {expected}."
                )
            if sample["targets"].shape != (
                int(config["data"]["max_assets"]),
                horizon,
            ):
                raise ValueError(f"{split} context {context} has invalid target shape.")
            cache[(context, split)] = dataset
    return cache


def _preflight(
    config: dict[str, Any], selected_contexts: list[int] | None = None
) -> None:
    zarr_path = Path(config["data"]["zarr_path"])
    group = zarr.open_group(str(zarr_path), mode="r")
    feature_shape = group["X"].shape
    expected_shape = (
        int(config["data"]["max_assets"]),
        int(config["data"]["feature_count"]),
    )
    if feature_shape[1:] != expected_shape:
        raise ValueError(
            f"Zarr has [N,F]={feature_shape[1:]}, expected {expected_shape}."
        )
    manifest_path = zarr_path.parent / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Zarr manifest not found: {manifest_path}")

    contexts = selected_contexts or [
        int(value)
        for value in config["data"]["context_length_experiments"].values()
    ]
    datasets = _make_dataset_cache(config, contexts)
    for context in contexts:
        print(
            f"Context {context}: "
            + ", ".join(
                f"{split}={len(datasets[(context, split)])}"
                for split in ("train", "validation", "test")
            )
            + " forecast origins."
        )
    print(
        f"Downstream preflight passed for {config['data']['market'].upper()}: "
        f"{feature_shape[1]} assets, "
        f"{feature_shape[2]} features, H1-H{max(config['data']['prediction_horizons'])}."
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


def _print_return_evaluation(
    run_name: str,
    split_metric_rows: list[dict[str, Any]],
    split_total_metric_rows: list[dict[str, Any]],
    report_horizons: list[int],
) -> None:
    print(
        f"\n{run_name}: cumulative log-return evaluation "
        "(metrics are MAE/RMSE)",
        flush=True,
    )
    totals = pd.DataFrame(split_total_metric_rows)
    print(
        totals[["split", "origin_count", "n_valid", "mae", "rmse"]].to_string(
            index=False, float_format=lambda value: f"{value:.6f}"
        ),
        flush=True,
    )

    metrics = pd.DataFrame(split_metric_rows)
    split_order = {"train": 0, "validation": 1, "test": 2}
    selected = metrics[
        (metrics["group"] == "all")
        & metrics["horizon"].isin(report_horizons)
    ].assign(
        _split_order=lambda frame: frame["split"].map(split_order)
    ).sort_values(["_split_order", "horizon"])
    selected = selected.drop(columns="_split_order")
    print(
        f"\nSelected horizon matrix: {report_horizons}",
        flush=True,
    )
    print(
        selected[["split", "horizon", "n_valid", "mae", "rmse"]].to_string(
            index=False, float_format=lambda value: f"{value:.6f}"
        ),
        flush=True,
    )


def _run_one(
    *,
    config: dict[str, Any],
    dataset_cache: dict[tuple[int, str], Any],
    context: int,
    backbone_name: str,
    method: str,
    label_fraction: float | None,
    device: torch.device,
    smoke: bool,
    volatility_groups: np.ndarray,
    tickers: list[str],
) -> None:
    seed = int(config["training"]["seed"])
    _set_seed(seed)
    training_config = dict(config["training"])
    train_dataset = dataset_cache[(context, "train")]
    validation_dataset = dataset_cache[(context, "validation")]
    test_dataset = dataset_cache[(context, "test")]

    fraction_name = "na" if label_fraction is None else f"{label_fraction:g}"
    universe_name = Path(config["data"]["zarr_path"]).parent.name
    run_name = (
        f"{universe_name}_context_{context}_{backbone_name}_"
        f"{method}_labels_{fraction_name}"
    )
    ablation = config.get("ablation_run", {})
    run_name = ablation.get("run_name", run_name)
    output_root = _resolve_path(config["output"]["directory"])
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    result_metadata = {
        "market": config["data"]["market"],
        "universe": universe_name,
        "price_currency": config["data"]["price_currency"],
        "context_length": context,
        "backbone": backbone_name,
        "method": method,
        "label_fraction": label_fraction,
        "seed": seed,
        "max_horizon": max(int(x) for x in config["data"]["prediction_horizons"]),
        "tickers": tickers,
        "volatility_groups": dict(zip(tickers, volatility_groups.tolist())),
        "data_config": config["data"],
        "model_config": config["model"],
        "evaluated_splits": ["train", "validation", "test"],
        "saved_prediction_splits": (
            ["test"] if config["evaluation"].get("save_predictions", True) else []
        ),
    }

    if smoke:
        training_config["epochs"] = 1
        training_config["patience"] = 1
        training_config["batch_size"] = 2
        training_config["num_workers"] = 0
        training_config["warmup_epochs"] = 0
        training_config["decay_epochs"] = 0
        train_dataset = Subset(train_dataset, range(min(2, len(train_dataset))))
        validation_dataset = Subset(
            validation_dataset, range(min(2, len(validation_dataset)))
        )
        test_dataset = Subset(test_dataset, range(min(2, len(test_dataset))))
    elif label_fraction is not None:
        indices = select_training_indices(
            len(train_dataset), label_fraction, seed=seed
        )
        train_dataset = Subset(train_dataset, indices.tolist())
        result_metadata["training_origin_count"] = len(indices)
    if method == "random_initialization":
        training_config["backbone_learning_rate"] = float(
            training_config["random_initialization_backbone_learning_rate"]
        )
    result_metadata["effective_training_config"] = training_config
    if ablation:
        result_metadata["ablation"] = ablation
        result_metadata["run_signature"] = ablation["signature"]
    result_metadata["pretraining_config"] = (
        config["pretraining"]["configs"].get(backbone_name)
        if backbone_name != "none"
        else None
    )
    result_metadata["pretraining_checkpoint"] = (
        config["pretraining"]["checkpoints"].get(backbone_name)
        if method in {"frozen_backbone_probe", "full_finetune"}
        else None
    )

    batch_size = int(training_config["batch_size"])
    num_workers = int(training_config.get("num_workers", 0))
    train_loader = _dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        seed=seed,
    )
    train_evaluation_loader = _dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )
    validation_loader = _dataloader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )
    test_loader = _dataloader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )

    model: MarketForecaster | None = None
    if method != "zero_return_baseline":
        backbone = None
        if ablation.get("use_market", True):
            pretrain_config = _load_yaml(config["pretraining"]["configs"][backbone_name])
            checkpoint_path = None
            if method in {"frozen_backbone_probe", "full_finetune"}:
                checkpoint_path = _resolve_path(config["pretraining"]["checkpoints"][backbone_name])
            backbone = build_market_backbone(
                pretrain_config,
                checkpoint_path=checkpoint_path,
                checkpoint_state_keys=config["pretraining"]["checkpoint_state_keys"],
            )
        model = MarketForecaster(
            backbone,
            input_features=int(config["data"]["feature_count"]),
            num_assets=int(config["data"]["max_assets"]),
            horizons=result_metadata["max_horizon"],
            ticker_embedding_dim=int(config["model"]["ticker_embedding_dim"]),
            head_dimensions=tuple(
                int(dimension)
                for dimension in config["model"]["regression_head_dimensions"]
            ),
            dropout=float(config["model"]["dropout"]),
            freeze_backbone=(method == "frozen_backbone_probe"),
            use_market=ablation.get("use_market", True),
            use_latest=ablation.get("use_latest", True),
            use_ticker=ablation.get("use_ticker", True),
            latest_feature_dim=ablation.get("latest_feature_dim"),
        ).to(device)
        if ablation:
            result_metadata["parameter_count"] = sum(p.numel() for p in model.parameters())
            result_metadata["trainable_parameter_count"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            result_metadata["head_input_width"] = model.head[0].in_features
        history = train_forecaster(
            model,
            train_loader,
            validation_loader,
            training_config=training_config,
            device=device,
            checkpoint_path=run_dir / "best.pt",
            run_metadata=result_metadata,
            resume_path=run_dir / "last.pt" if ablation else None,
            stop_after_epoch=ablation.get("stop_after_epoch"),
            resume_existing=not ablation.get("training_only", False) and not smoke,
        )
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if ablation.get("training_only", False):
            (run_dir / "metadata.json").write_text(json.dumps(result_metadata, indent=2), encoding="utf-8")
            return

    volatility_groups_for_metrics = (
        volatility_groups
        if config["evaluation"].get("group_by_volatility", False)
        else None
    )
    split_metric_rows = []
    split_price_metric_rows = []
    split_total_metric_rows = []
    split_price_total_metric_rows = []
    test_predictions = None
    test_price_forecasts = None
    test_metric_rows = None
    test_price_metric_rows = None
    test_total_metrics = None
    test_total_price_metrics = None
    evaluation_loaders = {
        "train": train_evaluation_loader,
        "validation": validation_loader,
        "test": test_loader,
    }

    for split, loader in evaluation_loaders.items():
        print(f"Evaluating {split} split...", flush=True)
        predictions = collect_predictions(model, loader, device)
        price_forecasts = reconstruct_price_forecasts(predictions)
        origin_count = int(predictions["predictions"].shape[0])

        metric_rows = calculate_metrics(
            predictions["targets"],
            predictions["predictions"],
            predictions["target_mask"],
            volatility_groups=volatility_groups_for_metrics,
        )
        price_metric_rows = calculate_metrics(
            price_forecasts["targets"],
            price_forecasts["predictions"],
            price_forecasts["target_mask"],
            volatility_groups=volatility_groups_for_metrics,
        )
        total_metrics = calculate_total_metrics(
            predictions["targets"],
            predictions["predictions"],
            predictions["target_mask"],
        )
        total_price_metrics = calculate_total_metrics(
            price_forecasts["targets"],
            price_forecasts["predictions"],
            price_forecasts["target_mask"],
        )

        split_metric_rows.extend(
            {
                "run": run_name,
                "split": split,
                "origin_count": origin_count,
                **row,
            }
            for row in metric_rows
        )
        split_price_metric_rows.extend(
            {
                "run": run_name,
                "split": split,
                "origin_count": origin_count,
                "price_currency": config["data"]["price_currency"],
                **row,
            }
            for row in price_metric_rows
        )
        split_total_metric_rows.append(
            {
                "run": run_name,
                "split": split,
                "origin_count": origin_count,
                **total_metrics,
            }
        )
        split_price_total_metric_rows.append(
            {
                "run": run_name,
                "split": split,
                "origin_count": origin_count,
                "price_currency": config["data"]["price_currency"],
                **total_price_metrics,
            }
        )
        print(
            f"{split.capitalize()} evaluation complete: "
            f"return MAE={total_metrics['mae']:.6f}, "
            f"RMSE={total_metrics['rmse']:.6f}",
            flush=True,
        )

        if split == "test":
            test_predictions = predictions
            test_price_forecasts = price_forecasts
            test_metric_rows = metric_rows
            test_price_metric_rows = price_metric_rows
            test_total_metrics = total_metrics
            test_total_price_metrics = total_price_metrics

    if (
        test_predictions is None
        or test_price_forecasts is None
        or test_metric_rows is None
        or test_price_metric_rows is None
        or test_total_metrics is None
        or test_total_price_metrics is None
    ):
        raise RuntimeError("Downstream evaluation did not produce test results.")

    pd.DataFrame(split_metric_rows).to_csv(
        run_dir / "split_metrics.csv", index=False
    )
    pd.DataFrame(split_price_metric_rows).to_csv(
        run_dir / "split_price_metrics.csv", index=False
    )
    pd.DataFrame(split_total_metric_rows).to_csv(
        run_dir / "split_total_metrics.csv", index=False
    )
    pd.DataFrame(split_price_total_metric_rows).to_csv(
        run_dir / "split_price_total_metrics.csv", index=False
    )

    metrics = pd.DataFrame(test_metric_rows)
    metrics.insert(0, "run", run_name)
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    report_horizons = [
        int(horizon) for horizon in config["evaluation"]["report_horizons"]
    ]
    _print_return_evaluation(
        run_name,
        split_metric_rows,
        split_total_metric_rows,
        report_horizons,
    )
    summary = metrics[metrics["horizon"].isin(report_horizons)]
    summary.to_csv(run_dir / "summary_horizons.csv", index=False)
    price_metrics = pd.DataFrame(test_price_metric_rows)
    price_metrics.insert(0, "price_currency", config["data"]["price_currency"])
    price_metrics.insert(0, "run", run_name)
    price_metrics.to_csv(run_dir / "price_metrics.csv", index=False)
    price_summary = price_metrics[
        price_metrics["horizon"].isin(report_horizons)
    ]
    price_summary.to_csv(run_dir / "price_summary_horizons.csv", index=False)
    pd.DataFrame([{"run": run_name, **test_total_metrics}]).to_csv(
        run_dir / "total_metrics.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "run": run_name,
                "price_currency": config["data"]["price_currency"],
                **test_total_price_metrics,
            }
        ]
    ).to_csv(run_dir / "price_total_metrics.csv", index=False)
    if config["evaluation"].get("save_predictions", True):
        save_predictions(
            run_dir / "predictions.npz",
            test_predictions,
            tickers,
            price_forecasts=test_price_forecasts,
            price_currency=config["data"]["price_currency"],
        )
    (run_dir / "experiment_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "metadata.json").write_text(
        json.dumps(result_metadata, indent=2), encoding="utf-8"
    )
    print(
        f"{run_name}: completed; test return MAE={test_total_metrics['mae']:.6f}; "
        f"price MAE={test_total_price_metrics['mae']:.6f} "
        f"{config['data']['price_currency']}; "
        f"results={run_dir}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    parser.add_argument(
        "--config",
        default="configs/downstream/forecast_id.yaml",
        help="Downstream experiment YAML.",
    )
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Run one CPU epoch on two samples with random initialization.",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Run the selected downstream experiment matrix.",
    )
    parser.add_argument("--context", type=int, choices=(1, 21))
    parser.add_argument("--backbone", choices=(*BACKBONES, "all"), default="all")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument("--label-fraction", type=float)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    config, _ = _load_config(args.config)
    contexts = [
        int(value)
        for value in config["data"]["context_length_experiments"].values()
    ]
    if args.context is not None:
        if args.context not in contexts:
            parser.error(f"Context {args.context} is not configured.")
        contexts = [args.context]
    if args.preflight:
        _preflight(config, contexts)
        return 0

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )

    if args.smoke:
        contexts = [args.context or 1]
        smoke_backbone = (
            "jepa_id_100"
            if config["data"]["market"] == "id"
            else "jepa_us_100"
        )
        selected_backbones = [smoke_backbone]
        selected_methods = ["random_initialization"]
        fractions = [1.0]
        device = torch.device("cpu")
    else:
        selected_backbones = (
            list(BACKBONES) if args.backbone == "all" else [args.backbone]
        )
        selected_methods = (
            list(config["experiments"])
            if args.method == "all"
            else [args.method]
        )
        fractions = (
            [args.label_fraction]
            if args.label_fraction is not None
            else [float(x) for x in config["evaluation"]["label_fractions"]]
        )

    dataset_cache = _make_dataset_cache(config, contexts)
    dataset_dir = Path(config["data"]["zarr_path"]).parent
    tickers = _load_tickers(dataset_dir)
    volatility_groups = training_volatility_groups(dataset_dir)
    if len(tickers) != int(config["data"]["max_assets"]):
        raise ValueError("Ticker count does not match configured max_assets.")
    if volatility_groups.shape != (len(tickers),):
        raise ValueError("Training volatility groups do not match ticker count.")

    def run_selected_experiments() -> None:
        supervised_methods = [
            method
            for method in selected_methods
            if method != "zero_return_baseline"
        ]
        for context in contexts:
            if "zero_return_baseline" in selected_methods:
                _run_one(
                    config=config,
                    dataset_cache=dataset_cache,
                    context=context,
                    backbone_name="none",
                    method="zero_return_baseline",
                    label_fraction=None,
                    device=device,
                    smoke=False,
                    volatility_groups=volatility_groups,
                    tickers=tickers,
                )
            for backbone_name in selected_backbones:
                for method in supervised_methods:
                    method_fractions = [1.0] if args.smoke else fractions
                    for fraction in method_fractions:
                        _run_one(
                            config=config,
                            dataset_cache=dataset_cache,
                            context=context,
                            backbone_name=backbone_name,
                            method=method,
                            label_fraction=fraction,
                            device=device,
                            smoke=args.smoke,
                            volatility_groups=volatility_groups,
                            tickers=tickers,
                        )

    if args.smoke:
        with tempfile.TemporaryDirectory(
            prefix="jepa-downstream-smoke-"
        ) as temp_dir:
            config["output"]["directory"] = temp_dir
            run_selected_experiments()
    else:
        run_selected_experiments()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
