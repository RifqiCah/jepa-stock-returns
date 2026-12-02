from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

VENDOR_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "equities-jepa"
if str(VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(VENDOR_ROOT))

from equitiesjepa.scripts.train_joint import EMASchedule, WSDSchedule


def test_wsd_applies_initial_and_final_learning_rates_on_training_updates() -> None:
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW([parameter], lr=0.5)
    scheduler = WSDSchedule(
        optimizer,
        warmup_steps=2,
        anneal_steps=2,
        T_max=8,
        start_lr=0.1,
        ref_lr=1.0,
        final_lr=0.2,
    )

    learning_rates = []
    for _ in range(8):
        learning_rates.append(optimizer.param_groups[0]["lr"])
        scheduler.step()

    assert learning_rates[0] == pytest.approx(0.1)
    assert learning_rates[-1] == pytest.approx(0.2)
    assert learning_rates[1:7] == pytest.approx([1.0] * 6)


def test_ema_uses_configured_start_and_end_on_first_and_last_updates() -> None:
    scheduler = EMASchedule(
        start_momentum=0.996,
        end_momentum=0.9999,
        total_steps=8,
    )

    momenta = [scheduler.step() for _ in range(8)]

    assert momenta[0] == pytest.approx(0.996)
    assert momenta[-1] == pytest.approx(0.9999)
    assert momenta == sorted(momenta)
