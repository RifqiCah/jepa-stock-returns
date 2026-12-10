from __future__ import annotations

from pathlib import Path

import yaml

from scripts.run_return_multiseed import _expected_runs, make_seed_config


def test_return_multiseed_config_targets_cumulative_return_only() -> None:
    config_path = Path("configs/downstream/forecast_id_multiseed.yaml")
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    assert config["data"]["target"] == "cumulative_log_return"
    assert config["data"]["context_length_experiments"] == {"context_21": 21}
    assert config["evaluation"]["label_fractions"] == [1.0]
    assert config["experiments"] == ["full_finetune", "random_initialization"]


def test_return_multiseed_runs_three_pretrained_backbones_and_random_control() -> None:
    expected = _expected_runs(21)

    assert len(expected) == 4
    assert sum(method == "full_finetune" for _, method in expected.values()) == 3
    assert expected[
        "id_100_context_21_jepa_id_100_random_initialization_labels_1"
    ] == ("jepa_id_100", "random_initialization")


def test_return_seed_config_preserves_target_and_changes_output_without_mutation() -> None:
    original = {
        "data": {"target": "cumulative_log_return"},
        "training": {"seed": 42, "epochs": 200},
        "output": {"directory": "old-results"},
    }

    seeded = make_seed_config(original, 63, Path("new-results"))

    assert seeded["data"]["target"] == "cumulative_log_return"
    assert seeded["training"] == {"seed": 63, "epochs": 200}
    assert seeded["output"]["directory"] == str(Path("new-results").resolve())
    assert original["training"]["seed"] == 42
    assert original["output"]["directory"] == "old-results"
