"""Supervised training utilities for multi-horizon forecasts."""

from __future__ import annotations

from pathlib import Path
import random
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .model import MarketForecaster, forward_batch


class WarmupStableDecay:
    """Linear warmup, stable phase, and linear WSD cooldown per parameter group."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        steps_per_epoch: int,
        epochs: int,
        warmup_epochs: int,
        decay_epochs: int,
        start_factor: float,
        final_factor: float,
    ) -> None:
        if steps_per_epoch <= 0 or epochs <= 0:
            raise ValueError("WSD requires positive step and epoch counts.")
        if warmup_epochs < 0 or decay_epochs < 0:
            raise ValueError("WSD warmup and decay epochs cannot be negative.")
        if warmup_epochs + decay_epochs > epochs:
            raise ValueError("WSD warmup and decay cannot exceed total epochs.")
        if not 0.0 <= start_factor <= 1.0 or not 0.0 <= final_factor <= 1.0:
            raise ValueError("WSD start and final factors must be in [0, 1].")
        self.optimizer = optimizer
        self.total_steps = steps_per_epoch * epochs
        self.warmup_steps = steps_per_epoch * warmup_epochs
        self.decay_steps = steps_per_epoch * decay_epochs
        self.start_factor = start_factor
        self.final_factor = final_factor
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.step_index = 0

    def step(self) -> None:
        index = min(self.step_index, self.total_steps - 1)
        decay_start = self.total_steps - self.decay_steps
        if self.warmup_steps and index < self.warmup_steps:
            if self.warmup_steps == 1:
                factor = 1.0
            else:
                progress = index / (self.warmup_steps - 1)
                factor = self.start_factor + progress * (1.0 - self.start_factor)
        elif self.decay_steps and index >= decay_start:
            if self.decay_steps == 1:
                progress = 1.0
            else:
                progress = (index - decay_start) / (self.decay_steps - 1)
            factor = 1.0 + progress * (self.final_factor - 1.0)
        else:
            factor = 1.0

        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor
        self.step_index += 1


def masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor
) -> torch.Tensor:
    if prediction.shape != target.shape or target_mask.shape != target.shape:
        raise ValueError("Prediction, target, and target_mask shapes must match.")
    valid_count = target_mask.sum()
    if valid_count.item() == 0:
        raise ValueError("A batch has no valid forecast targets.")
    squared_error = (prediction - target).square()
    return (squared_error * target_mask.to(squared_error.dtype)).sum() / valid_count


def _epoch_loss(
    model: MarketForecaster,
    loader: DataLoader,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None,
    lr_scheduler: WarmupStableDecay | None,
    gradient_clip_norm: float,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_targets = 0

    for batch in loader:
        targets = batch["targets"].to(device, non_blocking=True)
        target_mask = batch["target_mask"].to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            prediction = forward_batch(model, batch, device)
            loss = masked_mse(prediction, targets, target_mask)
            if training:
                loss.backward()
                if gradient_clip_norm > 0:
                    nn.utils.clip_grad_norm_(
                        (
                            parameter
                            for parameter in model.parameters()
                            if parameter.requires_grad
                        ),
                        gradient_clip_norm,
                    )
                if lr_scheduler is not None:
                    lr_scheduler.step()
                optimizer.step()

        count = int(target_mask.sum().item())
        total_loss += float(loss.detach().item()) * count
        total_targets += count

    if total_targets == 0:
        raise ValueError("The data loader produced no valid targets.")
    return total_loss / total_targets


def train_forecaster(
    model: MarketForecaster,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    training_config: Mapping[str, Any],
    device: torch.device,
    checkpoint_path: str | Path,
    run_metadata: Mapping[str, Any],
    resume_path: str | Path | None = None,
    stop_after_epoch: int | None = None,
    resume_existing: bool = True,
) -> list[dict[str, float]]:
    """Train with validation early stopping and save the best checkpoint."""
    parameter_groups: list[dict[str, Any]] = [
        {
            "params": [
                parameter
                for parameter in (model.ticker_embedding.parameters() if model.ticker_embedding is not None else [])
                if parameter.requires_grad
            ],
            "lr": float(training_config["ticker_embedding_learning_rate"]),
            "name": "ticker_embedding",
        },
        {
            "params": [
                parameter
                for parameter in model.head.parameters()
                if parameter.requires_grad
            ],
            "lr": float(training_config["regression_head_learning_rate"]),
            "name": "regression_head",
        },
    ]
    backbone_parameters = [
        parameter
        for parameter in (model.backbone.parameters() if model.backbone is not None else [])
        if parameter.requires_grad
    ]
    if backbone_parameters:
        parameter_groups.append(
            {
                "params": backbone_parameters,
                "lr": float(
                    training_config.get(
                        "backbone_learning_rate",
                        training_config["regression_head_learning_rate"],
                    )
                ),
                "name": "backbone",
            }
        )
    optimizer = torch.optim.AdamW(
        [group for group in parameter_groups if group["params"]],
        weight_decay=float(training_config["weight_decay"]),
    )

    epochs = int(training_config["epochs"])
    patience = int(training_config["patience"])
    min_delta = float(training_config.get("min_delta", 0.0))
    gradient_clip_norm = float(training_config.get("gradient_clip_norm", 1.0))
    if epochs <= 0 or patience <= 0 or min_delta < 0:
        raise ValueError("epochs and patience must be positive; min_delta nonnegative.")
    if training_config.get("lr_schedule") != "wsd":
        raise ValueError("Downstream training requires the configured WSD scheduler.")
    scheduler = WarmupStableDecay(
        optimizer,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
        warmup_epochs=int(training_config["warmup_epochs"]),
        decay_epochs=int(training_config["decay_epochs"]),
        start_factor=float(training_config["wsd_start_factor"]),
        final_factor=float(training_config["wsd_final_factor"]),
    )

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    start_epoch = 0
    resume_path = Path(resume_path) if resume_path is not None else None
    if resume_existing and resume_path is not None and resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state["run_signature"] != run_metadata.get("run_signature"):
            raise ValueError("CONFLICT: resume checkpoint signature does not match this run.")
        if not checkpoint_path.is_file():
            raise ValueError("Resume requires the corresponding best checkpoint.")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.step_index = state["scheduler_step"]
        start_epoch = state["epoch"]
        best_loss, best_epoch = state["best_loss"], state["best_epoch"]
        epochs_without_improvement = state["patience_count"]
        history = state["history"]
        random.setstate(state["python_rng"])
        nr = state["numpy_rng"]
        np.random.set_state((nr[0], np.asarray(nr[1], dtype=np.uint32), nr[2], nr[3], nr[4]))
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        for name, loader in (("train", train_loader), ("validation", validation_loader)):
            if loader.generator is not None and state["loader_rng"].get(name) is not None:
                loader.generator.set_state(state["loader_rng"][name])
        print(f"Resuming after epoch {start_epoch}", flush=True)
    final_epoch = min(epochs, stop_after_epoch) if stop_after_epoch is not None else epochs
    for epoch in range(start_epoch, final_epoch):
        if epochs_without_improvement >= patience:
            break
        started = time.perf_counter()
        train_loss = _epoch_loss(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            gradient_clip_norm=gradient_clip_norm,
        )
        validation_loss = _epoch_loss(
            model,
            validation_loader,
            device,
            optimizer=None,
            lr_scheduler=None,
            gradient_clip_norm=gradient_clip_norm,
        )
        history_row = {
            "epoch": float(epoch + 1),
            "train_masked_mse": train_loss,
            "validation_masked_mse": validation_loss,
        }
        if resume_path is not None:
            history_row["epoch_seconds"] = time.perf_counter() - started
        history_row.update(
            {
                f"lr_{group['name']}": float(group["lr"])
                for group in optimizer.param_groups
            }
        )
        history.append(history_row)

        if validation_loss < best_loss - min_delta:
            best_loss = validation_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            _atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "best_validation_masked_mse": best_loss,
                    "run_metadata": dict(run_metadata),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if resume_path is not None:
            nr = np.random.get_state()
            _atomic_torch_save({
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler_step": scheduler.step_index, "epoch": epoch + 1,
                "best_loss": best_loss, "best_epoch": best_epoch,
                "patience_count": epochs_without_improvement, "history": history,
                "run_signature": run_metadata.get("run_signature"),
                "python_rng": random.getstate(),
                "numpy_rng": [nr[0], nr[1].tolist(), nr[2], nr[3], nr[4]],
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                "loader_rng": {name: loader.generator.get_state() if loader.generator is not None else None
                               for name, loader in (("train", train_loader), ("validation", validation_loader))},
            }, resume_path)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train masked MSE={train_loss:.6f} | "
            f"validation masked MSE={validation_loss:.6f} | "
            f"best validation MSE={best_loss:.6f} (epoch {best_epoch}) | "
            f"patience={epochs_without_improvement}/{patience}",
            flush=True,
        )
        if epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}; "
                f"best checkpoint is from epoch {best_epoch}.",
                flush=True,
            )
            break

    if not checkpoint_path.is_file():
        raise RuntimeError("Training ended without saving a best checkpoint.")
    best_state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model"], strict=True)
    return history


def _atomic_torch_save(state: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def select_training_indices(
    sample_count: int, fraction: float, seed: int
) -> np.ndarray:
    """Select a deterministic, representative subset of training origins."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("label fraction must be in (0, 1].")
    selected_count = max(1, int(np.ceil(sample_count * fraction)))
    if selected_count == sample_count:
        return np.arange(sample_count, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(
        rng.choice(sample_count, size=selected_count, replace=False).astype(
            np.int64
        )
    )
