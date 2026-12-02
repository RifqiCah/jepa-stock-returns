"""Validate or launch an upstream JEPA pretraining experiment."""

from __future__ import annotations

import argparse
import copy
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import importlib
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Callable, TextIO

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY_ROOT = PROJECT_ROOT / "third_party" / "equities-jepa"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jepa_skripsi.pretraining.data import CrossSectionDataset, MarketMaskCollator


def _load_and_validate_config(config_path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pretraining config not found: {path}")

    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Pretraining config must be a YAML mapping: {path}")

    required_sections = (
        "tokenizer",
        "model",
        "data",
        "stride_schedule",
        "mask",
        "optimization",
        "loss",
        "logging",
        "meta",
    )
    missing_sections = [
        section for section in required_sections if section not in config
    ]
    if missing_sections:
        raise ValueError(f"Missing pretraining config sections: {missing_sections}")

    data_config = config["data"]
    zarr_path = Path(data_config["zarr_path"])
    if not zarr_path.is_absolute():
        zarr_path = PROJECT_ROOT / zarr_path
    zarr_path = zarr_path.resolve()
    data_config["zarr_path"] = str(zarr_path)

    dataset = CrossSectionDataset(
        zarr_path,
        split="train",
        max_assets=int(data_config["max_assets"]),
    )
    tokenizer_config = config["tokenizer"]
    model_config = config["model"]
    if int(tokenizer_config["dim_input"]) != dataset.num_features:
        raise ValueError(
            "tokenizer.dim_input does not match the Zarr feature dimension."
        )
    if int(tokenizer_config["dim_hidden"]) != int(model_config["dim"]):
        raise ValueError(
            "tokenizer.dim_hidden must match model.dim for joint pretraining."
        )

    clip_length = int(data_config["clip_length"])
    stride_schedule = config["stride_schedule"]
    expected_phases = ("phase1", "phase2", "phase3")
    if set(stride_schedule) != set(expected_phases):
        raise ValueError(
            "stride_schedule must define exactly phase1, phase2, and phase3."
        )
    strides = []
    phase_epochs = 0
    for phase_name in expected_phases:
        phase = stride_schedule[phase_name]
        phase_strides = phase["strides"]
        phase_weights = phase["weights"]
        epochs = int(phase["epochs"])
        if epochs <= 0:
            raise ValueError(f"Stride phase {phase_name!r} must have epochs > 0.")
        phase_epochs += epochs
        if not phase_strides or len(phase_strides) != len(phase_weights):
            raise ValueError(
                f"Stride phase {phase_name!r} must pair each stride with a weight."
            )
        if any(int(stride) <= 0 for stride in phase_strides):
            raise ValueError(f"Stride phase {phase_name!r} has a nonpositive stride.")
        weights = [float(weight) for weight in phase_weights]
        if any(not math.isfinite(weight) or weight < 0 for weight in weights) or sum(
            weights
        ) <= 0:
            raise ValueError(f"Stride phase {phase_name!r} has invalid weights.")
        strides.extend(int(stride) for stride in phase_strides)

    if phase_epochs != int(config["optimization"]["epochs"]):
        raise ValueError(
            "The stride phase epoch counts must sum to optimization.epochs."
        )
    if not strides:
        raise ValueError("The stride schedule must define at least one stride.")
    largest_delta = (clip_length - 1) * max(strides)
    if dataset.num_features <= 0:
        raise ValueError("The processed dataset has no features.")
    if len(dataset) <= largest_delta:
        raise ValueError(
            f"Training split has {len(dataset)} days, insufficient for "
            f"clip_length={clip_length} and max stride={max(strides)}."
        )
    if int(model_config["max_delta"]) < largest_delta:
        raise ValueError(
            "model.max_delta is too small for the configured clip and strides."
        )

    batch_size = int(data_config["batch_size"])
    samples_per_epoch = int(data_config["samples_per_epoch"])
    num_workers = int(data_config.get("num_workers", 0))
    if batch_size <= 0 or samples_per_epoch <= 0 or num_workers < 0:
        raise ValueError("Pretraining batch, sample, and worker counts are invalid.")
    divisor = batch_size * max(1, num_workers)
    if samples_per_epoch % divisor != 0:
        raise ValueError(
            "samples_per_epoch must be divisible by batch_size times "
            "num_workers so epoch and scheduler steps agree."
        )
    if config["meta"].get("dtype", "bfloat16") not in {"bfloat16", "float32"}:
        raise ValueError("meta.dtype must be 'bfloat16' or 'float32'.")

    mask_config = config["mask"]
    MarketMaskCollator(
        clip_length=clip_length,
        num_tokens=int(tokenizer_config["num_tokens"]),
        min_visible_ratio=float(mask_config["min_visible_ratio"]),
        causal_ratio=float(mask_config["causal_ratio"]),
        block_type_weights=mask_config.get(
            "block_type_weights", (1.0, 1.0, 1.0)
        ),
    )

    if not (THIRD_PARTY_ROOT / "equitiesjepa" / "scripts" / "train_joint.py").is_file():
        raise FileNotFoundError("The vendored JEPA training entry point is missing.")
    return config, path


def _load_torch() -> Any:
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "PyTorch could not be loaded. Preflight can run without it, but "
            "pretraining requires a working PyTorch installation."
        ) from exc
    return torch


class _Tee:
    def __init__(self, console: TextIO, log_file: TextIO) -> None:
        self.console = console
        self.log_file = log_file

    @property
    def encoding(self) -> str | None:
        return self.console.encoding

    def write(self, text: str) -> int:
        self.console.write(text)
        self.log_file.write(text)
        self.flush()
        return len(text)

    def flush(self) -> None:
        self.console.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return self.console.isatty()


def _run_with_artifact_log(config_path: Path, run: Callable[[], None]) -> None:
    log_dir = PROJECT_ROOT / "artifacts" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    log_path = log_dir / f"{config_path.stem}_{timestamp}.log"

    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        stdout = _Tee(sys.stdout, log_file)
        stderr = _Tee(sys.stderr, log_file)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            print(f"Run log: {log_path}")
            try:
                run()
            except BaseException:
                traceback.print_exc(file=log_file)
                raise


def _run_training(
    config: dict[str, Any],
    config_path: Path,
    *,
    smoke: bool,
    resume: bool,
    use_wandb: bool,
) -> None:
    torch = _load_torch()
    if not smoke and not torch.cuda.is_available():
        raise RuntimeError(
            "Full pretraining is blocked because CUDA is unavailable. "
            "Use --preflight now, or --smoke for a bounded CPU check."
        )
    if (
        not smoke
        and config["meta"].get("dtype", "bfloat16") == "bfloat16"
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "The selected CUDA device does not support bfloat16; update "
            "meta.dtype to float32 before training."
        )

    sys.path.insert(0, str(THIRD_PARTY_ROOT))
    os.chdir(PROJECT_ROOT)

    def invoke_trainer(
        trainer_config_path: Path, trainer_resume: bool, trainer_wandb: bool
    ) -> None:
        trainer = importlib.import_module("equitiesjepa.scripts.train_joint")
        trainer.main(
            argparse.Namespace(
                config=str(trainer_config_path),
                resume=trainer_resume,
                wandb=trainer_wandb,
                wandb_project="jepa-skripsi",
                wandb_name=None,
            )
        )

    if smoke:
        with tempfile.TemporaryDirectory(prefix="jepa-pretrain-smoke-") as temp_dir:
            smoke_config = copy.deepcopy(config)
            data_config = smoke_config["data"]
            data_config["samples_per_epoch"] = 2
            data_config["batch_size"] = 2
            data_config["num_workers"] = 0
            data_config["pin_memory"] = False
            smoke_config["optimization"]["epochs"] = 1
            smoke_config["optimization"]["warmup_epochs"] = 0
            smoke_config["optimization"]["anneal_epochs"] = 1
            smoke_config["logging"]["log_freq"] = 1
            smoke_config["logging"]["save_freq"] = 1
            smoke_config["meta"]["dtype"] = "float32"
            smoke_config["meta"]["output_dir"] = str(
                Path(temp_dir) / "checkpoints"
            )
            smoke_config_path = Path(temp_dir) / "config.yaml"
            smoke_config_path.write_text(
                yaml.safe_dump(smoke_config, sort_keys=False), encoding="utf-8"
            )
            invoke_trainer(smoke_config_path, False, False)
    else:
        invoke_trainer(config_path, resume, use_wandb)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML config.")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate config, Zarr, and trainer interfaces without importing PyTorch.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one tiny CPU epoch and write temporary checkpoints.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    if args.preflight and args.smoke:
        parser.error("--preflight and --smoke are mutually exclusive.")
    if (args.preflight or args.smoke) and (args.resume or args.wandb):
        parser.error("--resume and --wandb are only valid for a full training run.")

    config, config_path = _load_and_validate_config(args.config)
    if args.preflight:
        dataset = CrossSectionDataset(
            config["data"]["zarr_path"],
            split="train",
            max_assets=int(config["data"]["max_assets"]),
        )
        sample = dataset._read_numpy_item(0)
        if sample["X"].shape != (
            int(config["data"]["max_assets"]),
            dataset.num_features,
        ):
            raise ValueError("The first Zarr training sample has an invalid shape.")
        print(
            f"Preflight passed: X has {dataset.num_features} features; "
            f"train split has {len(dataset)} days; "
            f"{config['data']['max_assets']} assets configured; "
            f"samples_per_epoch={config['data']['samples_per_epoch']}."
        )
        return 0

    _run_with_artifact_log(
        config_path,
        lambda: _run_training(
            config,
            config_path,
            smoke=args.smoke,
            resume=args.resume,
            use_wandb=args.wandb,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
