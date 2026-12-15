"""Build the frozen Kaggle input ZIP and a three-cell ablation notebook."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


CELL1 = r'''# CELL 1 — Input package, source snapshot, dependencies, and GPU check.
# Add the supplied Ablation_ID100_Kaggle_Input.zip as a private Kaggle Dataset.
# Kaggle may unpack the ZIP automatically; both forms are supported.
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

SOURCES = ["jepa_id_100"]  # All sources: ["jepa_id_100", "jepa_us_100", "jepa_us_200"]
GROUPS = ["components", "features", "ticker"]
INPUT_LOCATION = ""       # Optional exact input ZIP path or directory containing package_manifest.json.
RESUME_LOCATION = ""      # Optional previous progress ZIP or extracted result folder from /kaggle/input.
PILOT_OK = False
EXPECTED_MANIFEST_SHA256 = "__MANIFEST_SHA__"
WORKING = Path("/kaggle/working")
WORKING.mkdir(parents=True, exist_ok=True)
os.chdir(WORKING)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def extract_checked(archive_path, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise ValueError("Invalid archive member path")
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"Damaged ZIP member: {bad}")
        archive.extractall(destination)

def execute(command, log_path, cwd=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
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
            raise RuntimeError(f"Command failed with code {code}; log: {log_path}")

if INPUT_LOCATION:
    candidate = Path(INPUT_LOCATION)
else:
    manifests = sorted(Path("/kaggle/input").rglob("package_manifest.json"))
    matches = [p.parent for p in manifests if digest(p) == EXPECTED_MANIFEST_SHA256]
    if not matches:
        matches = sorted(Path("/kaggle/input").rglob("Ablation_ID100_Kaggle_Input.zip"))
    if len(matches) != 1:
        raise RuntimeError("Set INPUT_LOCATION to the supplied input ZIP or its extracted directory.")
    candidate = matches[0]

staging = WORKING / "ablation_inputs"
if candidate.is_file():
    extract_checked(candidate, staging)
else:
    shutil.copytree(candidate, staging, dirs_exist_ok=True)
manifest_path = staging / "package_manifest.json"
if digest(manifest_path) != EXPECTED_MANIFEST_SHA256:
    raise RuntimeError("Notebook and input package versions differ.")
package = json.loads(manifest_path.read_text(encoding="utf-8"))
for relative, expected in package["files"].items():
    path = staging / relative
    if not path.is_file() or digest(path) != expected:
        raise RuntimeError(f"Input checksum mismatch: {relative}")
PROJECT_ROOT = staging / "project"

if RESUME_LOCATION:
    restored = WORKING / "ablation_restored"
    source = Path(RESUME_LOCATION)
    if source.is_file():
        extract_checked(source, restored)
    else:
        shutil.copytree(source, restored, dirs_exist_ok=True)
    found = list(restored.rglob("input_identity.json"))
    if len(found) != 1:
        raise RuntimeError("Resume archive must contain exactly one result directory.")
    RUN_ROOT = found[0].parent
else:
    if "RUN_ROOT" not in globals():
        RUN_ROOT = WORKING / ("ablation_id100_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
RUN_ROOT.mkdir(parents=True, exist_ok=True)
shutil.copy2(manifest_path, RUN_ROOT / "input_package_manifest.json")
BOOTSTRAP_LOG = RUN_ROOT / "logs" / "notebook_setup.log"
execute([sys.executable, "-m", "pip", "install", "-r", str(PROJECT_ROOT / "requirements.txt")], BOOTSTRAP_LOG)
execute([sys.executable, "-m", "pip", "install", "-e", str(PROJECT_ROOT), "--no-deps"], BOOTSTRAP_LOG)
execute(["nvidia-smi"], BOOTSTRAP_LOG)
execute([sys.executable, "-c", "import torch; print('PyTorch', torch.__version__); assert torch.cuda.is_available(), 'Enable Kaggle GPU'; print(torch.cuda.get_device_name(0))"], BOOTSTRAP_LOG)
RUNNER = PROJECT_ROOT / "scripts" / "run_return_ablation.py"
COMMON = [sys.executable, "-u", str(RUNNER), "--config", str(PROJECT_ROOT / "configs/downstream/forecast_id_ablation.yaml"),
          "--device", "cuda", "--output-directory", str(RUN_ROOT), "--sources", *SOURCES, "--groups", *GROUPS]
print("Setup verified. Results:", RUN_ROOT)
'''

CELL2 = r'''# CELL 2 — Check frozen data/references; pilot one full-data epoch per architecture.
# Pilot weights are separate and never reused for final training.
execute(COMMON + ["--preflight", "--no-archive"], RUN_ROOT / "logs/notebook_preflight.log", PROJECT_ROOT)
execute(COMMON + ["--pilot"], RUN_ROOT / "logs/notebook_pilot.log", PROJECT_ROOT)
pilot_state = json.loads((RUN_ROOT / "run_manifest.json").read_text(encoding="utf-8"))
if pilot_state["status"] != "PILOT_VERIFIED":
    raise RuntimeError("GPU pilot did not pass. Do not run cell 3.")
PILOT_OK = True
import csv
durations = {}
for path in sorted((RUN_ROOT / "pilot").glob("*/history.csv")):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
    timing = json.loads((path.parent / "timing.json").read_text(encoding="utf-8"))
    seconds = float(rows[0]["epoch_seconds"])
    variant = meta["ablation"]["variant"]
    durations[variant] = seconds
    peak = timing["cuda_peak_reserved_bytes"] / 1024**3
    print(f"{variant}: first epoch {seconds:.1f} s, peak reserved CUDA {peak:.2f} GiB")
jobs = json.loads((RUN_ROOT / "experiment_matrix.json").read_text(encoding="utf-8"))
estimate = sum(durations[j["variant"]] for j in jobs) * 200 / 3600
print(f"{len(jobs)} training jobs + Persistence evaluation, seed 42.")
print(f"Illustrative 200-epoch training budget: {estimate:.2f} h, before final evaluation and ZIP.")
print("This is not an ETA: early stopping, warm-up, and Random/pretrained differences affect actual time.")
'''

CELL3 = r'''# CELL 3 — Train/evaluate, preserve progress, verify final ZIP, and show download links.
if not globals().get("PILOT_OK", False):
    raise RuntimeError("Run cell 2 successfully first.")
from IPython.display import FileLink, display
try:
    execute(COMMON + ["--run"], RUN_ROOT / "logs/notebook_full_run.log", PROJECT_ROOT)
    state = json.loads((RUN_ROOT / "run_manifest.json").read_text(encoding="utf-8"))
    if state["status"] != "COMPLETED":
        raise RuntimeError("Experiment matrix is not complete.")
    archive_path = RUN_ROOT.parent / (RUN_ROOT.name + ".zip")
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Final ZIP failed CRC verification.")
        names = set(archive.namelist())
        for job in state["jobs"]:
            prefix = RUN_ROOT.name + "/runs/" + job["run_name"] + "/"
            for name in ("complete.json", "metadata.json", "best.pt", "last.pt", "history.csv", "predictions.npz", "total_metrics.csv"):
                if prefix + name not in names:
                    raise RuntimeError(f"Missing final artifact: {prefix + name}")
    print("COMPLETED — ZIP verified:", archive_path)
    print(f"ZIP size: {archive_path.stat().st_size / 1024**3:.2f} GiB")
finally:
    # If the runner failed, its FAILED/INTERRUPTED ZIP and earlier progress ZIP remain available.
    # Hard kernel shutdown cannot execute this block; download/persist progress between sessions.
    for path in sorted(RUN_ROOT.parent.glob(RUN_ROOT.name + "*.zip")):
        display(FileLink(str(path.relative_to(WORKING))))
'''


def notebook(path: Path, manifest_sha: str):
    cells = [CELL1.replace("__MANIFEST_SHA__", manifest_sha), CELL2, CELL3]
    for cell in cells:
        ast.parse(cell)
    document = dict(nbformat=4, nbformat_minor=5, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }, cells=[dict(id=f"ablation-cell-{i}", cell_type="code", execution_count=None,
                   metadata={}, outputs=[], source=source.splitlines(keepends=True)) for i, source in enumerate(cells, 1)])
    path.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")


def build(output: Path, notebook_path: Path):
    files = set()
    for folder in ("src", "scripts", "configs", "tests", "docs", "third_party/equities-jepa"):
        for p in (ROOT / folder).rglob("*"):
            if p.is_file() and p.suffix in (".py", ".yaml", ".md") and "__pycache__" not in p.parts:
                files.add(p)
    files.update(ROOT / name for name in ("requirements.txt", "pyproject.toml", "README.md"))
    dataset = ROOT / "data/processed/ipo_before_2015/id_100"
    files.update(p for p in dataset.rglob("*") if p.is_file())
    tickers = json.loads((dataset / "tickers.json").read_text(encoding="utf-8"))
    files.update(ROOT / "data/raw_with_warmup/id" / f"{ticker}.csv" for ticker in tickers)
    for source in ("id_100", "us_100", "us_200"):
        files.add(ROOT / "artifacts/checkpoints" / source / "epoch_200.pt")
    for source, method in [(s, "full_finetune") for s in ("jepa_id_100", "jepa_us_100", "jepa_us_200")] + [("jepa_id_100", "random_initialization")]:
        directory = ROOT / "artifacts/results/downstream/id_100" / f"id_100_context_21_{source}_{method}_labels_1"
        for p in directory.iterdir():
            if p.suffix in (".json", ".csv", ".yaml", ".npz"):
                files.add(p)
    evidence = ROOT.parent / "BAB_6_HANDOVER"
    pretraining = list(csv.DictReader((evidence / "tables/csv/pretraining_summary.csv").open(encoding="utf-8-sig")))
    verification = []
    for row in pretraining:
        path = ROOT.parent / row["checkpoint"]
        actual = sha256(path)
        if actual != row["checkpoint_sha256"]:
            raise ValueError(f"CONFLICT: checkpoint changed since thesis audit: {path}")
        verification.append(dict(source=row["panel"], status="VERIFIED", sha256=actual))
    registry = list(csv.DictReader((evidence / "02_EXPERIMENT_REGISTRY.csv").open(encoding="utf-8-sig")))
    for row in registry:
        path = ROOT.parent / row["predictions"] if row["predictions"] else None
        if path in files:
            if sha256(path) != row["sha256"]:
                raise ValueError(f"CONFLICT: reference predictions changed since thesis audit: {path}")
    hashes = {"project/" + p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(files)}
    manifest = dict(format_version=1, description="Frozen ID100 ablation inputs, code, OHLCV, three checkpoints and seed42 controls",
                    files=hashes, checkpoint_audit=verification,
                    git_base=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("package_manifest.json", manifest_bytes)
        for path in sorted(files):
            archive.write(path, "project/" + path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Input ZIP CRC verification failed.")
    temp.replace(output)
    notebook(notebook_path, manifest_sha)
    info = dict(input_zip=str(output), input_zip_sha256=sha256(output), bytes=output.stat().st_size,
                files=len(files), manifest_sha256=manifest_sha, notebook=str(notebook_path))
    output.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "Ablation_ID100_Kaggle_Input.zip")
    parser.add_argument("--notebook", type=Path, default=ROOT.parent / "Ablation_ID100_Kaggle.ipynb")
    args = parser.parse_args()
    build(args.output, args.notebook)
