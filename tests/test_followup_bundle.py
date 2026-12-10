from __future__ import annotations

import csv
from pathlib import Path

from scripts.run_followup_bundle import _expected_return_runs, _validate_return_outputs


def test_return_bundle_accepts_only_new_seed_outputs(tmp_path: Path) -> None:
    return_base = tmp_path / "return"
    result_root = return_base / "return_id100_multiseed_test"
    required_run_files = (
        "metadata.json",
        "best.pt",
        "history.csv",
        "metrics.csv",
        "total_metrics.csv",
        "summary_horizons.csv",
        "predictions.npz",
    )

    for seed in (63, 73):
        for run_name in _expected_return_runs():
            run_directory = result_root / f"seed_{seed}" / run_name
            run_directory.mkdir(parents=True)
            for name in required_run_files:
                (run_directory / name).touch()

    for name in (
        "seed_horizon_metrics.csv",
        "seed_total_metrics.csv",
        "seed_horizon_summary.csv",
    ):
        (result_root / name).touch()
    with (result_root / "seed_total_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=("n_seeds",))
        writer.writeheader()
        writer.writerow({"n_seeds": 2})

    assert _validate_return_outputs(return_base) == result_root
