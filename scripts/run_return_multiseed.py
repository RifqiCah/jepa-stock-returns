"""Repeat primary cumulative-log-return JEPA runs with isolated random seeds."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER = PROJECT_ROOT / "scripts" / "run_downstream.py"
BACKBONES = ("jepa_id_100", "jepa_us_100", "jepa_us_200")
RANDOM_INITIALIZATION_BACKBONE = "jepa_id_100"
OLD_SEED42_ROOT = PROJECT_ROOT / "artifacts" / "results" / "downstream" / "id_100"


def _read_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    return config


def make_seed_config(
    config: dict[str, Any], seed: int, output_directory: Path
) -> dict[str, Any]:
    seeded_config = deepcopy(config)
    seeded_config["training"]["seed"] = seed
    seeded_config["output"]["directory"] = str(output_directory.resolve())
    return seeded_config


def _run_logged(label: str, command: list[str], log_path: Path) -> None:
    print(f"\n=== Starting {label} ===", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError(f"Could not capture output for {label}.")
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"{label} failed; inspect log: {log_path}")
    print(f"=== Finished {label}; log: {log_path} ===", flush=True)


def _expected_runs(context: int) -> dict[str, tuple[str, str]]:
    expected = {
        f"id_100_context_{context}_{backbone}_full_finetune_labels_1": (
            backbone,
            "full_finetune",
        )
        for backbone in BACKBONES
    }
    expected[
        f"id_100_context_{context}_{RANDOM_INITIALIZATION_BACKBONE}_random_initialization_labels_1"
    ] = (RANDOM_INITIALIZATION_BACKBONE, "random_initialization")
    return expected


def _verify_metadata(run_directory: Path, seed: int, backbone: str, method: str) -> None:
    with (run_directory / "metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    matches = (
        metadata.get("seed") == seed
        and metadata.get("context_length") == 21
        and metadata.get("backbone") == backbone
        and metadata.get("method") == method
        and metadata.get("label_fraction") == 1.0
        and metadata.get("data_config", {}).get("target") == "cumulative_log_return"
        and metadata.get("model_config", {}).get("dropout") == 0.1
    )
    if not matches:
        raise ValueError(f"Run metadata does not match expected return settings: {run_directory}")


def _collect_seed_metrics(
    result_directory: Path,
    *,
    seed: int,
    expected_run_names: dict[str, tuple[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    horizon_rows: list[dict[str, Any]] = []
    total_rows: list[dict[str, Any]] = []
    for run_name, (backbone, method) in expected_run_names.items():
        run_directory = result_directory / run_name
        required = (
            "metadata.json",
            "experiment_config.yaml",
            "best.pt",
            "history.csv",
            "split_metrics.csv",
            "split_total_metrics.csv",
            "summary_horizons.csv",
            "predictions.npz",
        )
        missing = [name for name in required if not (run_directory / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Run is incomplete: {run_directory}; missing {missing}"
            )
        _verify_metadata(run_directory, seed, backbone, method)

        with (run_directory / "split_metrics.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            for row in csv.DictReader(file):
                horizon_rows.append(
                    {
                        "seed": seed,
                        "backbone": backbone,
                        "method": method,
                        "split": row["split"],
                        "group": row["group"],
                        "horizon": int(row["horizon"]),
                        "n_valid": int(row["n_valid"]),
                        "mae": float(row["mae"]),
                        "rmse": float(row["rmse"]),
                    }
                )
        with (run_directory / "split_total_metrics.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            for row in csv.DictReader(file):
                total_rows.append(
                    {
                        "seed": seed,
                        "backbone": backbone,
                        "method": method,
                        "split": row["split"],
                        "n_valid": int(row["n_valid"]),
                        "mae": float(row["mae"]),
                        "rmse": float(row["rmse"]),
                    }
                )
    return horizon_rows, total_rows


def _write_metrics_summary(
    output_directory: Path,
    seeds: list[int],
    expected_run_names: dict[str, tuple[str, str]],
    seed42_root: Path | None,
) -> None:
    horizon_rows: list[dict[str, Any]] = []
    total_rows: list[dict[str, Any]] = []
    seed_directories = [(seed, output_directory / f"seed_{seed}") for seed in seeds]
    if seed42_root is not None:
        seed_directories.append((42, seed42_root))
    for seed, seed_directory in seed_directories:
        horizons, totals = _collect_seed_metrics(
            seed_directory, seed=seed, expected_run_names=expected_run_names
        )
        horizon_rows.extend(horizons)
        total_rows.extend(totals)

    horizon_fields = (
        "seed", "backbone", "method", "split", "group", "horizon",
        "n_valid", "mae", "rmse",
    )
    with (output_directory / "seed_horizon_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=horizon_fields)
        writer.writeheader()
        writer.writerows(horizon_rows)

    total_fields = (
        "seed", "backbone", "method", "split", "n_valid", "mae", "rmse",
    )
    with (output_directory / "seed_total_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=total_fields)
        writer.writeheader()
        writer.writerows(total_rows)

    horizon_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in horizon_rows:
        key = (
            row["backbone"], row["method"], row["split"],
            row["group"], row["horizon"],
        )
        horizon_groups[key].append(row)
    summary_fields = (
        "backbone", "method", "split", "group", "horizon", "n_seeds",
        "mae_mean", "mae_std", "rmse_mean", "rmse_std",
    )
    with (output_directory / "seed_horizon_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        for key, rows in sorted(horizon_groups.items()):
            maes = [row["mae"] for row in rows]
            rmses = [row["rmse"] for row in rows]
            writer.writerow(
                {
                    "backbone": key[0],
                    "method": key[1],
                    "split": key[2],
                    "group": key[3],
                    "horizon": key[4],
                    "n_seeds": len(rows),
                    "mae_mean": statistics.mean(maes),
                    "mae_std": statistics.stdev(maes) if len(maes) > 1 else "",
                    "rmse_mean": statistics.mean(rmses),
                    "rmse_std": statistics.stdev(rmses) if len(rmses) > 1 else "",
                }
            )

    total_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in total_rows:
        total_groups[(row["backbone"], row["method"], row["split"])].append(row)
    total_summary_fields = (
        "backbone", "method", "split", "n_seeds",
        "mae_mean", "mae_std", "rmse_mean", "rmse_std",
    )
    with (output_directory / "seed_total_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=total_summary_fields)
        writer.writeheader()
        for key, rows in sorted(total_groups.items()):
            maes = [row["mae"] for row in rows]
            rmses = [row["rmse"] for row in rows]
            writer.writerow(
                {
                    "backbone": key[0],
                    "method": key[1],
                    "split": key[2],
                    "n_seeds": len(rows),
                    "mae_mean": statistics.mean(maes),
                    "mae_std": statistics.stdev(maes) if len(maes) > 1 else "",
                    "rmse_mean": statistics.mean(rmses),
                    "rmse_std": statistics.stdev(rmses) if len(rmses) > 1 else "",
                }
            )


def _verify_prediction_alignment(reference_path: Path, candidate_path: Path) -> None:
    keys = ("targets", "target_mask", "origin_dates", "tickers")
    with np.load(reference_path, allow_pickle=False) as reference:
        with np.load(candidate_path, allow_pickle=False) as candidate:
            for key in keys:
                if not np.array_equal(reference[key], candidate[key]):
                    raise ValueError(
                        f"Return prediction artifacts are not aligned for {key}: "
                        f"{candidate_path}"
                    )


def _archive_results(result_root: Path, zip_path: Path, result_tag: str) -> None:
    if zip_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ZIP: {zip_path}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for file_path in result_root.rglob("*"):
            if file_path.is_file():
                archive_name = (
                    Path("downstream")
                    / "id_100"
                    / result_tag
                    / file_path.relative_to(result_root)
                )
                archive.write(file_path, archive_name.as_posix())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/downstream/forecast_id_multiseed.yaml",
        help="Cumulative-log-return ID-100 experiment config.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[63, 73])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--seed42-root",
        type=Path,
        default=OLD_SEED42_ROOT,
        help="Existing seed-42 results root; read-only and used in summaries.",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Do not create a standalone ZIP (for inclusion in a combined bundle).",
    )
    args = parser.parse_args()
    if (
        not args.seeds
        or any(seed <= 0 for seed in args.seeds)
        or len(set(args.seeds)) != len(args.seeds)
        or 42 in args.seeds
    ):
        raise ValueError("Provide unique positive new seeds; seed 42 must not be rerun.")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    base_config = _read_config(config_path)
    if (
        base_config["data"].get("target") != "cumulative_log_return"
        or base_config["data"].get("context_length_experiments") != {"context_21": 21}
        or base_config["evaluation"].get("label_fractions") != [1.0]
        or base_config["experiments"] != ["full_finetune", "random_initialization"]
        or base_config["model"].get("dropout") != 0.1
    ):
        raise ValueError("Config must match the fixed context-21, fraction-1 return setup.")
    if base_config["training"].get("seed") != 63:
        raise ValueError("Config seed template must be 63.")

    base_output = Path(base_config["output"]["directory"])
    if not base_output.is_absolute():
        base_output = PROJECT_ROOT / base_output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_tag = f"return_id100_multiseed_{timestamp}"
    result_root = base_output / result_tag
    zip_path = PROJECT_ROOT.parent / f"{result_tag}.zip"
    if not args.no_archive and zip_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ZIP: {zip_path}")
    result_root.mkdir(parents=True, exist_ok=False)
    logs_directory = result_root / "logs"
    logs_directory.mkdir()

    _run_logged(
        "return_preflight",
        [
            sys.executable, "-u", str(RUNNER), "--config", str(config_path),
            "--preflight", "--context", "21",
        ],
        logs_directory / "preflight.log",
    )

    expected_run_names = _expected_runs(21)
    with tempfile.TemporaryDirectory(prefix="return_multiseed_configs_") as temp_dir:
        for seed in args.seeds:
            seed_output = result_root / f"seed_{seed}"
            seed_output.mkdir()
            seed_config = make_seed_config(base_config, seed, seed_output)
            temporary_config = Path(temp_dir) / f"forecast_id_seed_{seed}.yaml"
            with temporary_config.open("w", encoding="utf-8") as file:
                yaml.safe_dump(seed_config, file, sort_keys=False)

            common_command = [
                sys.executable, "-u", str(RUNNER), "--config",
                str(temporary_config), "--run", "--context", "21",
                "--device", args.device, "--label-fraction", "1.0",
            ]
            _run_logged(
                f"seed_{seed}_full_finetune",
                common_command + ["--backbone", "all", "--method", "full_finetune"],
                logs_directory / f"seed_{seed}_full_finetune.log",
            )
            _run_logged(
                f"seed_{seed}_random_initialization",
                common_command
                + [
                    "--backbone", RANDOM_INITIALIZATION_BACKBONE,
                    "--method", "random_initialization",
                ],
                logs_directory / f"seed_{seed}_random_initialization.log",
            )

    reference_predictions = (
        result_root
        / f"seed_{args.seeds[0]}"
        / next(iter(expected_run_names))
        / "predictions.npz"
    )
    for seed in args.seeds:
        for run_name in expected_run_names:
            _verify_prediction_alignment(
                reference_predictions,
                result_root / f"seed_{seed}" / run_name / "predictions.npz",
            )

    old_seed42_root = args.seed42_root
    if not old_seed42_root.is_absolute():
        old_seed42_root = (PROJECT_ROOT / old_seed42_root).resolve()
    if not old_seed42_root.is_dir():
        print(
            "Seed-42 return artifacts not found; summaries include only new seeds. "
            f"Pass --seed42-root when available: {old_seed42_root}",
            flush=True,
        )
        old_seed42_root = None
    else:
        for run_name in expected_run_names:
            _verify_prediction_alignment(
                reference_predictions,
                old_seed42_root / run_name / "predictions.npz",
            )
    _write_metrics_summary(
        result_root, args.seeds, expected_run_names, old_seed42_root
    )
    if not args.no_archive:
        _archive_results(result_root, zip_path, result_tag)
    print(f"\nReturn multi-seed results: {result_root}")
    if not args.no_archive:
        print(f"ZIP ready: {zip_path}")
    print(f"Horizon summary: {result_root / 'seed_horizon_summary.csv'}")
    print(f"Total summary: {result_root / 'seed_total_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
