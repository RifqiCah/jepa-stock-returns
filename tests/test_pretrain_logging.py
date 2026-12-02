from __future__ import annotations

import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import pytest

from scripts import pretrain


def test_training_output_is_tee_logged_and_failure_traceback_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pretrain, "PROJECT_ROOT", tmp_path)
    console_stdout = StringIO()
    console_stderr = StringIO()

    def failing_run() -> None:
        print("training output")
        print("training warning", file=sys.stderr)
        raise RuntimeError("training failed")

    with redirect_stdout(console_stdout), redirect_stderr(console_stderr):
        with pytest.raises(RuntimeError, match="training failed"):
            pretrain._run_with_artifact_log(
                Path("pretrain_id_100.yaml"), failing_run
            )

    log_files = list((tmp_path / "artifacts" / "logs").glob("pretrain_id_100_*.log"))
    assert len(log_files) == 1
    log_text = log_files[0].read_text(encoding="utf-8")
    assert "training output" in console_stdout.getvalue()
    assert "training warning" in console_stderr.getvalue()
    assert "training output" in log_text
    assert "training warning" in log_text
    assert "RuntimeError: training failed" in log_text
