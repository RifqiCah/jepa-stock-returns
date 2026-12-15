"""Run grouped ID100 ablations with seed 42, durable progress, and ZIP artifacts."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import torch
import yaml

from scripts import run_downstream as downstream
from jepa_skripsi.downstream.ablation import (
    SOURCES, DirectFeatureDataset, archive_results, atomic_json, completed_files,
    experiment_matrix, fingerprint, load_ablation_cache, prepare_ohlcv, sha256, tree_fingerprint,
    verify_alignment, verify_completed,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fixed_config(path):
    config, resolved = downstream._load_config(path)
    if (config["data"]["market"] != "id" or config["training"]["seed"] != 42
            or config["data"]["context_length_experiments"] != {"context_21": 21}
            or config["evaluation"]["label_fractions"] != [1.0]
            or config["data"]["feature_count"] != 28
            or config["data"]["max_assets"] != 100
            or config["data"]["prediction_horizons"] != [1, 100]
            or not config["evaluation"]["save_predictions"]
            or config["training"]["num_workers"] != 0):
        raise ValueError("Ablation requires ID100, seed42, context21, H1-H100, fraction1, 28 backbone features, workers0, saved predictions.")
    return config, resolved


def source_identity(config):
    dataset = Path(config["data"]["zarr_path"]).parent
    tickers = downstream._load_tickers(dataset)
    raw = downstream._resolve_path(config["ablation"]["raw_ohlcv_directory"])
    return dict(
        dataset=tree_fingerprint(dataset),
        raw_ohlcv={ticker: sha256(raw / f"{ticker}.csv") for ticker in tickers},
        runtime=dict(python=f"{sys.version_info.major}.{sys.version_info.minor}",
                     torch=str(torch.__version__), numpy=str(np.__version__), cuda=torch.version.cuda),
        code=fingerprint({p.relative_to(PROJECT_ROOT).as_posix(): sha256(p)
                          for folder in ("src", "scripts", "third_party/equities-jepa")
                          for p in sorted((PROJECT_ROOT / folder).rglob("*.py"))
                          if "__pycache__" not in p.parts}),
        pretraining={s: {"checkpoint": sha256(downstream._resolve_path(config["pretraining"]["checkpoints"][s])),
                         "config": downstream._load_yaml(config["pretraining"]["configs"][s])}
                     for s in SOURCES},
    )


def job_signature(config, identity, job, mode):
    protocol = {k: copy.deepcopy(config[k]) for k in ("data", "training_data", "training", "model", "evaluation")}
    protocol["data"]["zarr_path"] = "id_100/features.zarr"
    # Sources/groups/output locations are scheduling choices, not model identity.
    return fingerprint(dict(protocol=protocol, identity=identity, job=job, mode=mode))


def audit_references(config, cache, sources, root):
    """Verify actual test targets and fixed protocol before importing old controls."""
    reference_root = downstream._resolve_path(config["ablation"]["reference_directory"])
    records = []
    specs = [(s, "full_finetune") for s in sources] + [("jepa_id_100", "random_initialization")]
    dataset = cache[(21, "test")]
    tickers = downstream._load_tickers(Path(config["data"]["zarr_path"]).parent)
    samples = [dataset[i] for i in range(len(dataset))]
    targets = np.stack([x["targets"] for x in samples])
    masks = np.stack([x["target_mask"] for x in samples])
    dates = np.asarray([x["origin_date"] for x in samples])
    bases = np.stack([x["base_close"] for x in samples])
    futures = np.stack([x["future_close"] for x in samples])
    del samples
    for source, method in specs:
        name = f"id_100_context_21_{source}_{method}_labels_1"
        directory = reference_root / name
        metadata = read_json(directory / "metadata.json")
        if (metadata["seed"] != 42 or metadata["context_length"] != 21 or metadata["label_fraction"] != 1.0
                or metadata["model_config"] != config["model"] or metadata["method"] != method
                or metadata["backbone"] != source
                or metadata["effective_training_config"] != config["training"]
                or metadata.get("training_origin_count") != len(cache[(21, "train")])):
            raise ValueError(f"CONFLICT: reference protocol differs: {name}")
        for key in ("target", "target_price_basis", "target_price_column", "feature_count", "max_assets", "prediction_horizons"):
            if metadata["data_config"].get(key) != config["data"].get(key):
                raise ValueError(f"CONFLICT: reference data protocol differs: {name}/{key}")
        with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
            expected = dict(targets=targets, target_mask=masks, origin_dates=dates, tickers=np.asarray(tickers),
                            base_close=bases, future_close=futures)
            for key, value in expected.items():
                a = saved[key]
                equal = np.array_equal(a, value, equal_nan=True) if a.dtype.kind in "fc" else np.array_equal(a, value)
                if not equal:
                    raise ValueError(f"CONFLICT: reference support differs: {name}/{key}")
            recomputed = downstream.calculate_total_metrics(saved["targets"], saved["predictions"], saved["target_mask"])
        stored = pd.read_csv(directory / "total_metrics.csv").iloc[0]
        # Float32 reductions can differ across NumPy/CPU backends. Keep originals;
        # record exact deltas, enforce exact support counts, and bound metric drift.
        metric_rtol = 16 * np.finfo(np.float32).eps
        if int(stored["n_valid"]) != recomputed["n_valid"] or any(
                not np.isclose(stored[k], recomputed[k], rtol=metric_rtol, atol=1e-10) for k in ("mae", "rmse")):
            raise ValueError(f"CONFLICT: reference CSV/predictions disagree: {name}")
        destination = root / "references" / name
        destination.mkdir(parents=True, exist_ok=True)
        for p in directory.iterdir():
            if p.suffix in (".json", ".csv", ".yaml", ".npz"):
                shutil.copy2(p, destination / p.name)
        records.append(dict(run=name, status="VERIFIED", checks="protocol, origin dates, ticker order, targets, masks, prices, aggregate return metrics",
                            metric_rtol=float(metric_rtol), metric_atol=1e-10,
                            metric_deltas={k:float(recomputed[k]-stored[k]) for k in ("mae", "rmse")},
                            numerical_note="Within declared float32 tolerance; historical CSV kept unchanged. Backend cause not established.",
                            predictions_sha256=sha256(directory / "predictions.npz")))
    atomic_json(root / "reference_audit.json", records)


def prepare(config, sources, root):
    root.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(config["data"]["zarr_path"]).parent
    identity = source_identity(config)
    previous = root / "input_identity.json"
    if previous.exists():
        old = read_json(previous)
        if any(old[k] != identity[k] for k in identity):
            raise ValueError("CONFLICT: input or implementation changed since this output directory was created.")
    # Random is shared only when all selected pretrained architectures are identical.
    architecture = identity["pretraining"]["jepa_id_100"]["config"]
    for source in sources:
        for section in ("tokenizer", "model"):
            if identity["pretraining"][source]["config"][section] != architecture[section]:
                raise ValueError("CONFLICT: selected architectures differ; shared Random is not valid.")
    values = prepare_ohlcv(dataset_dir, downstream._resolve_path(config["ablation"]["raw_ohlcv_directory"]), root / "inputs")
    identity["ohlcv"] = sha256(root / "inputs" / "ohlcv_head.npy")
    if previous.exists() and read_json(previous) != identity:
        raise ValueError("CONFLICT: OHLCV data changed since the previous execution.")
    atomic_json(previous, identity)
    cache = load_ablation_cache(dataset_dir)
    audit_references(config, cache, sources, root)
    for folder in ("src", "scripts", "configs", "third_party/equities-jepa"):
        for p in (PROJECT_ROOT / folder).rglob("*"):
            if p.is_file() and p.suffix in (".py", ".yaml") and "__pycache__" not in p.parts:
                target = root / "source" / p.relative_to(PROJECT_ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
    for name in ("requirements.txt", "pyproject.toml"):
        shutil.copy2(PROJECT_ROOT / name, root / "source" / name)
    for name in ("manifest.json", "normalization.json", "dates.csv", "tickers.json"):
        shutil.copy2(dataset_dir / name, root / "inputs" / name)
    atomic_json(root / "environment.json", dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                cuda_available=torch.cuda.is_available(), cuda_version=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    print(f"Preflight VERIFIED: {len(values)} dates, {len(cache[(21,'train')])} train / {len(cache[(21,'validation')])} validation / {len(cache[(21,'test')])} test origins.", flush=True)
    return identity


def worker(args, config):
    root = args.output_directory.resolve()
    mode = "pilot" if args.pilot else "smoke" if args.smoke else "run"
    jobs = experiment_matrix(args.sources, args.groups)
    if args.worker == "persistence":
        job = dict(run_name="id100_persistence_seed42", variant="persistence", group="reference", backbone="none", method="zero_return_baseline")
    else:
        job = next(j for j in jobs if j["run_name"] == args.worker)
    identity = read_json(root / "input_identity.json")
    signature = job_signature(config, identity, job, mode)
    output = root / ("runs" if mode == "run" else mode)
    run_dir = output / job["run_name"]
    if mode == "run" and verify_completed(run_dir, signature):
        print(f"VERIFIED completed; skipping {job['run_name']}", flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / "run_identity.json"
    if marker.exists() and read_json(marker)["signature"] != signature:
        raise ValueError("CONFLICT: partial run signature differs.")
    atomic_json(marker, dict(signature=signature, job=job, mode=mode))
    downstream._set_seed(42)
    cache = load_ablation_cache(Path(config["data"]["zarr_path"]).parent)
    if job["variant"] == "ohlcv_head":
        values = np.load(root / "inputs" / "ohlcv_head.npy", mmap_mode="r")
        cache = {key: DirectFeatureDataset(ds, values) for key, ds in cache.items()}
    config = copy.deepcopy(config)
    config["output"]["directory"] = str(output)
    config["ablation_run"] = dict(job, signature=signature, training_only=mode == "pilot",
                                  stop_after_epoch=1 if mode == "pilot" else None)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    dataset_dir = Path(config["data"]["zarr_path"]).parent
    downstream._run_one(config=config, dataset_cache=cache, context=21,
                        backbone_name=job["backbone"], method=job["method"], label_fraction=1.0,
                        device=torch.device(args.device), smoke=mode == "smoke",
                        volatility_groups=downstream.training_volatility_groups(dataset_dir),
                        tickers=downstream._load_tickers(dataset_dir))
    atomic_json(run_dir / "timing.json", dict(seconds=time.perf_counter()-started,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if args.device == "cuda" else None))
    if mode == "run":
        reference = next((root / "references").glob("*/predictions.npz"))
        verify_alignment(reference, run_dir / "predictions.npz")
        with np.load(run_dir / "predictions.npz", allow_pickle=False) as arrays:
            if not np.isfinite(arrays["predictions"][arrays["target_mask"]]).all():
                raise ValueError("Nonfinite predictions on evaluated targets.")
        totals = pd.read_csv(run_dir / "total_metrics.csv").iloc[0]
        if not np.isfinite([totals["mae"], totals["rmse"]]).all() or int(totals["n_valid"]) <= 0:
            raise ValueError("Invalid aggregate evaluation metrics.")
        required = ["metadata.json", "predictions.npz", "split_metrics.csv", "total_metrics.csv", "experiment_config.yaml"]
        if job["method"] != "zero_return_baseline":
            required += ["best.pt", "last.pt", "history.csv"]
        if any(not (run_dir / name).is_file() for name in required):
            raise RuntimeError("Run artifacts are incomplete.")
        atomic_json(run_dir / "complete.json", dict(signature=signature, status="VERIFIED", files=completed_files(run_dir)))


def summarize(root, jobs):
    totals, horizons = [], []
    requested = {j["run_name"] for j in jobs} | {"id100_persistence_seed42"}
    for collection in ("references", "runs"):
        for directory in sorted((root / collection).glob("*")):
            if collection == "runs" and (directory.name not in requested or not (directory / "complete.json").exists()):
                continue
            for filename, target in (("total_metrics.csv", totals), ("metrics.csv", horizons)):
                path = directory / filename
                if path.exists():
                    frame = pd.read_csv(path)
                    frame["role"] = "reference" if collection == "references" else "new_experiment"
                    target.append(frame)
    if totals:
        pd.concat(totals, ignore_index=True).to_csv(root / "comparison_total_metrics.csv", index=False)
    if horizons:
        pd.concat(horizons, ignore_index=True).to_csv(root / "comparison_horizon_metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/downstream/forecast_id_ablation.yaml")
    parser.add_argument("--sources", nargs="+", choices=SOURCES)
    parser.add_argument("--groups", nargs="+", choices=("components", "features", "ticker"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-directory", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--no-archive", action="store_true")
    args = parser.parse_args()
    config, config_path = fixed_config(args.config)
    args.sources = args.sources or config["ablation"]["sources"]
    args.groups = args.groups or config["ablation"]["groups"]
    jobs = experiment_matrix(args.sources, args.groups)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Enable Kaggle GPU.")
    if args.worker:
        worker(args, config)
        return
    root = args.output_directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(status="RUNNING", seed=42, sources=args.sources, groups=args.groups,
                    jobs=jobs, started_utc=datetime.now(timezone.utc).isoformat(), completed=[])
    try:
        prepare(config, args.sources, root)
        atomic_json(root / "experiment_matrix.json", jobs)
        atomic_json(root / "run_manifest.json", manifest)
        print(f"Selected {len(jobs)} new training runs; seed42. Persistence is evaluated separately.", flush=True)
        if args.preflight:
            manifest["status"] = "PREFLIGHT_VERIFIED"
            return
        selected = jobs
        if args.pilot:
            seen = set()
            selected = []
            for job in jobs:
                if job["variant"] not in seen:
                    selected.append(job)
                    seen.add(job["variant"])
        names = [j["run_name"] for j in selected]
        if args.run:
            names.insert(0, "persistence")
        logs = root / "logs"
        logs.mkdir(exist_ok=True)
        mode_flag = "--pilot" if args.pilot else "--smoke" if args.smoke else "--run"
        for name in names:
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--config", str(config_path),
                       "--output-directory", str(root), "--device", args.device, "--sources", *args.sources,
                       "--groups", *args.groups, mode_flag, "--worker", name]
            with (logs / f"{mode_flag[2:]}_{name}.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, encoding="utf-8", errors="replace")
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    code = process.wait()
                except BaseException:
                    process.terminate()
                    process.wait()
                    raise
            if code:
                raise RuntimeError(f"Worker {name} failed with exit code {code}. See its log.")
            manifest["completed"].append(name)
            atomic_json(root / "run_manifest.json", manifest)
            if args.run:
                summarize(root, jobs)
            if not args.no_archive:
                archive_results(root, root.parent / f"{root.name}_PROGRESS.zip")
        manifest["status"] = "PILOT_VERIFIED" if args.pilot else "SMOKE_VERIFIED" if args.smoke else "COMPLETED"
    except BaseException as error:
        manifest["status"] = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"
        manifest["error"] = str(error)
        raise
    finally:
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(root / "run_manifest.json", manifest)
        if not args.no_archive:
            suffix = "" if manifest["status"] == "COMPLETED" else "_" + manifest["status"]
            path = archive_results(root, root.parent / f"{root.name}{suffix}.zip")
            print(f"ZIP verified: {path}", flush=True)


if __name__ == "__main__":
    main()
