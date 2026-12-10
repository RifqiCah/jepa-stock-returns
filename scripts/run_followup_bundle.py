"""Run return multi-seed and volatility XGBoost experiments into one ZIP bundle."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RETURN_CONFIG = PROJECT_ROOT / "configs" / "downstream" / "forecast_id_multiseed.yaml"
XGBOOST_CONFIG = (
    PROJECT_ROOT / "configs" / "downstream" / "volatility_id_100_xgboost.yaml"
)
RETURN_RUNNER = PROJECT_ROOT / "scripts" / "run_return_multiseed.py"
XGBOOST_RUNNER = PROJECT_ROOT / "scripts" / "run_volatility_xgboost.py"
RETURN_BACKBONES = ("jepa_id_100", "jepa_us_100", "jepa_us_200")


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping in {path}.")
    return config


def _write_yaml(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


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


def _expected_return_runs() -> set[str]:
    expected = {
        f"id_100_context_21_{backbone}_full_finetune_labels_1"
        for backbone in RETURN_BACKBONES
    }
    expected.add(
        "id_100_context_21_jepa_id_100_random_initialization_labels_1"
    )
    return expected


def _validate_seed42_root(seed42_root: Path) -> None:
    for run_name in _expected_return_runs():
        run_directory = seed42_root / run_name
        required = (
            "metadata.json",
            "split_metrics.csv",
            "split_total_metrics.csv",
            "summary_horizons.csv",
            "predictions.npz",
        )
        missing = [name for name in required if not (run_directory / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Seed-42 return artifacts incomplete at {run_directory}: {missing}. "
                "Attach the previous Kaggle results as an input or pass "
                "--seed42-root with the directory containing the four run folders."
            )
        with (run_directory / "metadata.json").open(encoding="utf-8") as file:
            metadata = json.load(file)
        if (
            metadata.get("seed") != 42
            or metadata.get("context_length") != 21
            or metadata.get("data_config", {}).get("target")
            != "cumulative_log_return"
        ):
            raise ValueError(f"Unexpected seed-42 return artifact: {run_directory}")


def _copy_provenance(bundle_root: Path, effective_return: Path, effective_xgb: Path) -> None:
    source_files = (
        Path("configs/data.yaml"),
        Path("configs/downstream/forecast_id.yaml"),
        Path("configs/downstream/forecast_id_multiseed.yaml"),
        Path("configs/downstream/volatility_id_100.yaml"),
        Path("configs/downstream/volatility_id_100_xgboost.yaml"),
        Path("configs/pretrain/pretrain_id_100.yaml"),
        Path("configs/pretrain/pretrain_us_100.yaml"),
        Path("configs/pretrain/pretrain_us_200.yaml"),
        Path("requirements.txt"),
        Path("README.md"),
        Path("scripts/run_downstream.py"),
        Path("scripts/run_followup_bundle.py"),
        Path("scripts/run_return_multiseed.py"),
        Path("scripts/run_volatility_xgboost.py"),
        Path("src/jepa_skripsi/downstream/xgboost_volatility.py"),
    )
    source_root = bundle_root / "provenance" / "source"
    for relative_path in source_files:
        source = PROJECT_ROOT / relative_path
        if not source.is_file():
            raise FileNotFoundError(f"Required provenance file missing: {source}")
        destination = source_root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _validate_return_outputs(return_base: Path) -> Path:
    result_directories = [
        path
        for path in return_base.glob("return_id100_multiseed_*")
        if path.is_dir()
    ]
    if len(result_directories) != 1:
        raise RuntimeError(
            f"Expected one isolated return run directory under {return_base}, "
            f"found {len(result_directories)}."
        )
    result_root = result_directories[0]
    required_summary = (
        "seed_horizon_metrics.csv",
        "seed_total_metrics.csv",
        "seed_horizon_summary.csv",
        "seed_total_summary.csv",
    )
    for name in required_summary:
        if not (result_root / name).is_file():
            raise FileNotFoundError(f"Return summary missing: {result_root / name}")

    expected_runs = _expected_return_runs()
    for seed in (63, 73):
        seed_root = result_root / f"seed_{seed}"
        for run_name in expected_runs:
            run_directory = seed_root / run_name
            required = (
                "metadata.json",
                "best.pt",
                "history.csv",
                "metrics.csv",
                "total_metrics.csv",
                "summary_horizons.csv",
                "predictions.npz",
            )
            missing = [
                name for name in required if not (run_directory / name).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Return run incomplete at {run_directory}: {missing}"
                )

    with (result_root / "seed_total_summary.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        summaries = list(csv.DictReader(file))
    if not summaries or any(int(row["n_seeds"]) != 3 for row in summaries):
        raise RuntimeError(
            "Return summary must include seeds 42, 63, and 73 for each model/split."
        )
    return result_root


def _validate_xgboost_outputs(output_directory: Path) -> None:
    required = (
        "metadata.json",
        "experiment_config.yaml",
        "xgboost_model.json",
        "validation_history.csv",
        "split_metrics.csv",
        "split_total_metrics.csv",
        "metrics.csv",
        "total_metrics.csv",
        "predictions.npz",
    )
    missing = [name for name in required if not (output_directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"XGBoost volatility output incomplete at {output_directory}: {missing}"
        )
    with (output_directory / "metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata.get("target") != "forward_realized_volatility":
        raise ValueError("XGBoost output must target forward realized volatility.")


def _make_zip(bundle_root: Path, zip_path: Path, result_tag: str) -> None:
    if zip_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ZIP: {zip_path}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for file_path in bundle_root.rglob("*"):
            if file_path.is_file():
                archive_name = Path(result_tag) / file_path.relative_to(bundle_root)
                archive.write(file_path, archive_name.as_posix())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[63, 73])
    parser.add_argument(
        "--seed42-root",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "results" / "downstream" / "id_100",
        help="Read-only previous return output root containing the four seed-42 runs.",
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable. Select a GPU accelerator in Kaggle.")
    if args.seeds != [63, 73]:
        raise ValueError("This bundle is configured to run only new seeds 63 and 73.")

    seed42_root = args.seed42_root
    if not seed42_root.is_absolute():
        seed42_root = (PROJECT_ROOT / seed42_root).resolve()
    _validate_seed42_root(seed42_root)

    required_paths = [
        Path("data/processed/ipo_before_2015/id_100/features.zarr"),
        Path("data/processed/ipo_before_2015/id_100/manifest.json"),
        Path("data/processed/ipo_before_2015/id_100/dates.csv"),
        Path("data/processed/ipo_before_2015/id_100/tickers.json"),
        *[
            Path(f"artifacts/checkpoints/{source}/epoch_200.pt")
            for source in ("id_100", "us_100", "us_200")
        ],
    ]
    missing = [str(path) for path in required_paths if not (PROJECT_ROOT / path).exists()]
    if missing:
        raise FileNotFoundError(
            "Required dataset/checkpoints missing:\n" + "\n".join(missing)
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_tag = f"return_multiseed_and_volatility_xgboost_{timestamp}"
    bundle_root = PROJECT_ROOT.parent / result_tag
    zip_path = PROJECT_ROOT.parent / f"{result_tag}.zip"
    if bundle_root.exists() or zip_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing bundle: {result_tag}")
    bundle_root.mkdir(parents=False)
    logs_directory = bundle_root / "logs"
    logs_directory.mkdir()

    return_base = bundle_root / "results" / "return"
    xgb_output = bundle_root / "results" / "volatility_xgboost"
    return_base.mkdir(parents=True)

    return_config = _read_yaml(RETURN_CONFIG)
    return_config["output"]["directory"] = str(return_base)
    effective_return = bundle_root / "provenance" / "effective" / RETURN_CONFIG.name
    _write_yaml(effective_return, return_config)

    xgb_config = _read_yaml(XGBOOST_CONFIG)
    xgb_config["output"]["directory"] = str(xgb_output.parent)
    effective_xgb = bundle_root / "provenance" / "effective" / XGBOOST_CONFIG.name
    _write_yaml(effective_xgb, xgb_config)
    _copy_provenance(bundle_root, effective_return, effective_xgb)

    _run_logged(
        "return_multiseed_preflight",
        [
            sys.executable, "-u", str(RUNNER), "--config", str(effective_return),
            "--preflight", "--context", "21",
        ],
        logs_directory / "return_preflight.log",
    )
    _run_logged(
        "volatility_xgboost_preflight",
        [
            sys.executable, "-u", str(XGBOOST_RUNNER), "--config",
            str(effective_xgb), "--preflight",
        ],
        logs_directory / "xgboost_preflight.log",
    )
    _run_logged(
        "return_multiseed",
        [
            sys.executable, "-u", str(PROJECT_ROOT / "scripts" / "run_return_multiseed.py"),
            "--config", str(effective_return), "--device", args.device,
            "--seeds", "63", "73", "--seed42-root", str(seed42_root),
            "--no-archive",
        ],
        logs_directory / "return_multiseed.log",
    )
    _run_logged(
        "volatility_xgboost",
        [
            sys.executable, "-u", str(XGBOOST_RUNNER), "--config",
            str(effective_xgb), "--output-directory", str(xgb_output),
            "--no-archive",
        ],
        logs_directory / "xgboost.log",
    )

    return_result = _validate_return_outputs(return_base)
    _validate_xgboost_outputs(xgb_output)
    (bundle_root / "run_manifest.json").write_text(
        json.dumps(
            {
                "result_tag": result_tag,
                "return_target": "cumulative_log_return",
                "return_context": 21,
                "new_return_seeds": args.seeds,
                "seed42_reference": str(seed42_root),
                "volatility_target": "forward_realized_volatility_21",
                "xgboost_runs": 1,
                "return_results": str(return_result),
                "xgboost_results": str(xgb_output),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _make_zip(bundle_root, zip_path, result_tag)
    print(f"\nBundle folder: {bundle_root}")
    print(f"ZIP ready to download: {zip_path}")
    print(f"ZIP size: {zip_path.stat().st_size / (1024**3):.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
