"""Run US200-FT, random initialization, and an LSTM volatility baseline.

The target is always the ID-100 21-day forward realized volatility.  All
experiments use the exact same split loader and the runner verifies that every
saved test prediction has identical origin dates, ticker order, and target
mask.  This script does not retrain JEPA pretraining checkpoints.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jepa_skripsi.downstream.lstm_volatility import lstm_config_from_mapping
from jepa_skripsi.downstream.volatility import (
    calculate_volatility_metrics,
    load_volatility_window_dataset,
    save_volatility_predictions,
)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with resolve_path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader(dataset: Any, *, batch_size: int, shuffle: bool, seed: int, workers: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=torch.cuda.is_available(), generator=generator,
    )


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError("Prediction, target, and mask shapes differ.")
    valid = mask.to(prediction.dtype)
    count = valid.sum()
    if count.item() == 0:
        raise ValueError("No valid targets in batch.")
    return ((prediction - target).square() * valid).sum() / count


def run_lstm(
    *, config: dict[str, Any], dataset_cache: dict[str, Any], seed: int,
    device: torch.device, run_dir: Path, tickers: list[str], smoke: bool,
) -> dict[str, Any]:
    set_seed(seed)
    model_cfg = dict(config["lstm"])
    training_cfg = dict(config["lstm_training"])
    if smoke:
        training_cfg.update({"epochs": 1, "patience": 1, "batch_size": 2})
        datasets = {
            split: torch.utils.data.Subset(dataset_cache[split], range(min(2, len(dataset_cache[split]))))
            for split in ("train", "validation", "test")
        }
    else:
        datasets = dataset_cache
    model = lstm_config_from_mapping(model_cfg, num_assets=len(tickers)).to(device)
    batch_size = int(training_cfg["batch_size"])
    workers = int(training_cfg.get("num_workers", 0))
    train_loader = loader(datasets["train"], batch_size=batch_size, shuffle=True, seed=seed, workers=workers)
    val_loader = loader(datasets["validation"], batch_size=batch_size, shuffle=False, seed=seed, workers=workers)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    epochs = int(training_cfg["epochs"])
    patience = int(training_cfg["patience"])
    min_delta = float(training_cfg.get("min_delta", 0.0))
    clip = float(training_cfg.get("gradient_clip_norm", 0.0))
    best_loss = float("inf")
    best_epoch = 0
    without_improvement = 0
    history: list[dict[str, float]] = []
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "best.pt"

    def epoch_pass(data_loader: DataLoader, training: bool) -> float:
        model.train(training)
        total, count = 0.0, 0
        for batch in data_loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                prediction = model(batch["features"].to(device), batch["asset_mask"].to(device))
                target = batch["targets"].to(device)
                mask = batch["target_mask"].to(device)
                loss = masked_mse(prediction, target, mask)
                if training:
                    loss.backward()
                    if clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                    optimizer.step()
            n = int(batch["target_mask"].sum().item())
            total += float(loss.detach().item()) * n
            count += n
        if count == 0:
            raise ValueError("No valid labels in loader.")
        return total / count

    for epoch in range(1, epochs + 1):
        train_loss = epoch_pass(train_loader, True)
        validation_loss = epoch_pass(val_loader, False)
        history.append({"epoch": epoch, "train_masked_mse": train_loss, "validation_masked_mse": validation_loss})
        if validation_loss < best_loss - min_delta:
            best_loss, best_epoch, without_improvement = validation_loss, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "best_validation_masked_mse": best_loss}, checkpoint)
        else:
            without_improvement += 1
        print(f"LSTM seed={seed} epoch={epoch}/{epochs} train={train_loss:.8f} val={validation_loss:.8f}", flush=True)
        if without_improvement >= patience:
            break
    if not checkpoint.is_file():
        raise RuntimeError("LSTM did not save a best checkpoint.")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    rows: list[dict[str, Any]] = []
    test_payload: dict[str, np.ndarray] | None = None
    model.eval()
    for split in ("train", "validation", "test"):
        eval_loader = loader(datasets[split], batch_size=batch_size, shuffle=False, seed=seed, workers=workers)
        pred, target, mask, baseline, dates = [], [], [], [], []
        with torch.no_grad():
            for batch in eval_loader:
                output = torch.exp(model(batch["features"].to(device), batch["asset_mask"].to(device))) - 1.0e-8
                pred.append(output.clamp_min(0).cpu().numpy())
                target.append(batch["raw_targets"].numpy())
                mask.append(batch["target_mask"].numpy().astype(bool))
                baseline.append(batch["baseline_predictions"].numpy())
                dates.extend(str(value) for value in batch["origin_date"])
        payload = {
            "predictions": np.concatenate(pred), "targets": np.concatenate(target),
            "target_mask": np.concatenate(mask), "baseline_predictions": np.concatenate(baseline),
            "origin_dates": np.asarray(dates, dtype=str),
        }
        metrics = calculate_volatility_metrics(payload["targets"], payload["predictions"], payload["target_mask"])
        rows.append({"split": split, "predictor": "lstm", "origin_count": len(dates), **metrics})
        baseline_metrics = calculate_volatility_metrics(
            payload["targets"], payload["baseline_predictions"], payload["target_mask"]
        )
        rows.append({"split": split, "predictor": "historical_volatility_persistence", "origin_count": len(dates), **baseline_metrics})
        if split == "test":
            test_payload = payload
    assert test_payload is not None
    pd.DataFrame(rows).to_csv(run_dir / "split_metrics.csv", index=False)
    pd.DataFrame([row for row in rows if row["split"] == "test"]).to_csv(run_dir / "metrics.csv", index=False)
    save_volatility_predictions(run_dir / "predictions.npz", test_payload, tickers, volatility_window=21)
    metadata = {
        "method": "lstm", "seed": seed, "market": "id", "universe": "id_100",
        "target": "forward_realized_volatility", "volatility_window": 21,
        "training_target_transform": "log(volatility + epsilon)", "epsilon": 1.0e-8,
        "architecture": model_cfg, "training": training_cfg,
        "configuration_origin": model_cfg["configuration_origin"],
        "implementation_status": model_cfg["implementation_status"],
        "model_role": model_cfg["model_role"],
        "lstm_config_source_status": model_cfg["source_status"],
        "lstm_config_source_note": model_cfg["source_note"],
        "evaluated_splits": ["train", "validation", "test"],
        "test_support": {"origin_dates": test_payload["origin_dates"].tolist(), "n_valid": int(test_payload["target_mask"].sum())},
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (run_dir / "experiment_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return {"run_dir": str(run_dir), "test": test_payload, "metrics": rows[-1], "metadata": metadata}


def support_signature(payload: dict[str, np.ndarray], tickers: list[str]) -> dict[str, Any]:
    return {
        "origin_dates": payload["origin_dates"].astype(str).tolist(),
        "tickers": tickers,
        "target_mask_sha256": __import__("hashlib").sha256(np.asarray(payload["target_mask"], dtype=np.uint8).tobytes()).hexdigest(),
        "shape": list(payload["target_mask"].shape),
        "n_valid": int(payload["target_mask"].sum()),
    }


def run_jepsa(config_path: Path, *, seed: int, experiment: dict[str, Any], output_dir: Path, log_path: Path, device: torch.device) -> None:
    config = load_yaml(config_path)
    config["training"] = dict(config["training"])
    config["training"]["seed"] = seed
    config["experiments"] = [experiment["method"]]
    config["output"] = {"directory": str(output_dir)}
    temp_config = output_dir.parent / f"config_seed_{seed}_{experiment['name']}.yaml"
    temp_config.parent.mkdir(parents=True, exist_ok=True)
    temp_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    # random_initialization does not load this checkpoint, but the existing
    # CLI still requires one of its valid backbone choices.
    backbone = "jepa_id_100" if experiment["method"] == "random_initialization" else experiment["backbone"]
    command = [sys.executable, "-u", str(PROJECT_ROOT / "scripts/run_volatility_downstream.py"), "--config", str(temp_config), "--run", "--device", device.type, "--backbone", backbone, "--method", experiment["method"]]
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(f"[{experiment['name']} seed={seed}] {line}", end="", flush=True)
            stream.write(line)
            stream.flush()
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"{experiment['name']} seed {seed} failed; see {log_path}")
    temp_config.unlink(missing_ok=True)


def find_prediction(root: Path) -> Path:
    candidates = sorted(root.rglob("predictions.npz"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one predictions.npz under {root}, found {len(candidates)}")
    return candidates[0]


def find_metrics(root: Path) -> Path:
    candidates = sorted(root.rglob("metrics.csv"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one metrics.csv under {root}, found {len(candidates)}")
    return candidates[0]


def write_manifest(run_root: Path, manifest: dict[str, Any]) -> None:
    (run_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def archive_run(run_root: Path) -> Path:
    archive = run_root.with_suffix(".zip")
    temporary = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(
        temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=3
    ) as zf:
        for path in sorted(run_root.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(run_root.parent))
    temporary.replace(archive)
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/downstream/volatility_multiseed_lstm.yaml")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--output-directory")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    if sum((args.preflight, args.smoke, args.run)) != 1:
        parser.error("choose exactly one of --preflight, --smoke, or --run")
    bundle_config = load_yaml(args.config)
    base_path = resolve_path(bundle_config["base_config"])
    base_config = load_yaml(base_path)
    seeds = args.seeds or [int(seed) for seed in bundle_config["seeds"]]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dataset_dir = resolve_path(base_config["data"]["zarr_path"]).parent
    cache = {split: load_volatility_window_dataset(dataset_dir, split, int(base_config["data"]["context_length"]), 21, float(base_config["evaluation"]["epsilon"])) for split in ("train", "validation", "test")}
    tickers = json.loads((dataset_dir / "tickers.json").read_text(encoding="utf-8"))
    if len(tickers) != int(base_config["data"]["max_assets"]):
        raise ValueError("Ticker count does not match ID-100 configuration")
    if int(base_config["data"]["feature_count"]) != int(bundle_config["lstm"]["input_features"]):
        raise ValueError("LSTM input_features must equal the ID-100 processed feature_count.")
    for name, checkpoint in base_config["pretraining"]["checkpoints"].items():
        checkpoint_path = resolve_path(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing pretraining checkpoint {name}: {checkpoint_path}")
    if args.preflight:
        print(f"Preflight passed: train={len(cache['train'])}, validation={len(cache['validation'])}, test={len(cache['test'])}, device={device}")
        print(f"LSTM source status: {bundle_config['lstm']['source_status']}")
        return 0
    if args.smoke:
        run_root = Path(tempfile.mkdtemp(prefix="volatility-multiseed-smoke-"))
        smoke = True
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        run_root = resolve_path(args.output_directory) if args.output_directory else resolve_path(bundle_config["output"]["directory"]) / f"run_{stamp}"
        run_root.mkdir(parents=True, exist_ok=True)
        smoke = False
    (run_root / "runtime.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "device_requested": args.device,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest: dict[str, Any] = {"status": "running", "seeds": seeds, "device": str(device), "target": "ID-100 forward_realized_volatility_21", "lstm_config_status": bundle_config["lstm"]["source_status"], "runs": []}
    (run_root / "bundle_config.yaml").write_text(yaml.safe_dump(bundle_config, sort_keys=False), encoding="utf-8")
    write_manifest(run_root, manifest)
    try:
        for seed in seeds:
            for experiment in bundle_config["experiments"]:
                run_dir = run_root / f"seed_{seed}" / experiment["name"]
                if experiment.get("runner") == "run_volatility_downstream.py":
                    log_path = run_root / "logs" / f"seed_{seed}_{experiment['name']}.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    run_jepsa(base_path, seed=seed, experiment=experiment, output_dir=run_dir, log_path=log_path, device=device)
                    prediction_path = find_prediction(run_dir)
                    with np.load(prediction_path, allow_pickle=False) as archive:
                        payload = {key: archive[key] for key in ("predictions", "targets", "target_mask", "baseline_predictions", "origin_dates")}
                    metrics_path = find_metrics(run_dir)
                    run_record = {"seed": seed, "experiment": experiment["name"], "run_dir": str(run_dir), "prediction_path": str(prediction_path), "metrics_path": str(metrics_path), "log_path": str(log_path), "support": support_signature(payload, tickers)}
                else:
                    result = run_lstm(config=bundle_config, dataset_cache=cache, seed=seed, device=device, run_dir=run_dir, tickers=tickers, smoke=smoke)
                    run_record = {"seed": seed, "experiment": experiment["name"], "run_dir": str(run_dir), "prediction_path": str(run_dir / "predictions.npz"), "metrics_path": str(run_dir / "metrics.csv"), "support": support_signature(result["test"], tickers)}
                manifest["runs"].append(run_record)
                manifest["last_completed"] = {"seed": seed, "experiment": experiment["name"]}
                write_manifest(run_root, manifest)
                print(f"Completed seed={seed} experiment={experiment['name']}", flush=True)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = repr(error)
        write_manifest(run_root, manifest)
        if args.archive:
            print(f"Partial artifact ZIP: {archive_run(run_root)}", flush=True)
        raise
    signatures = {json.dumps(record["support"], sort_keys=True) for record in manifest["runs"]}
    if len(signatures) != 1:
        raise RuntimeError("Test support differs between runs; refusing to produce a comparison artifact.")
    metric_frames = []
    for record in manifest["runs"]:
        frame = pd.read_csv(record["metrics_path"])
        frame["seed"] = int(record["seed"])
        frame["experiment"] = record["experiment"]
        metric_frames.append(frame)
    all_metrics = pd.concat(metric_frames, ignore_index=True)
    all_metrics.to_csv(run_root / "multiseed_test_metrics.csv", index=False)
    summary = (
        all_metrics.groupby(["experiment", "predictor"], as_index=False)
        .agg(
            seed_count=("seed", "nunique"),
            mae_mean=("mae", "mean"), mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
            n_valid_min=("n_valid", "min"), n_valid_max=("n_valid", "max"),
        )
    )
    summary["mae_std"] = summary["mae_std"].fillna(0.0)
    summary["rmse_std"] = summary["rmse_std"].fillna(0.0)
    summary.to_csv(run_root / "multiseed_summary.csv", index=False)
    manifest["support"] = manifest["runs"][0]["support"]
    manifest["status"] = "complete"
    write_manifest(run_root, manifest)
    if args.archive:
        archive = archive_run(run_root)
        print(f"Artifact ZIP: {archive}")
    print(f"Artifact directory: {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
