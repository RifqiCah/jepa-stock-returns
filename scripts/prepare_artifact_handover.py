"""Package existing research code and data without rerunning experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
DEFAULT_OUTPUT = WORKSPACE / "PENGUMPULAN_ARTIFAK_SKRIPSI_20261228"
CHUNK = 4 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def expand_sources(sources: list[tuple[Path, Path]]) -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for source, archive_root in sources:
        if not source.exists():
            raise FileNotFoundError(f"Sumber paket tidak ada: {source}")
        if source.is_symlink():
            raise ValueError(f"Symlink tidak dikemas: {source}")
        candidates = source.rglob("*") if source.is_dir() else [source]
        for path in candidates:
            if not path.is_file():
                continue
            if path.is_symlink():
                raise ValueError(f"Symlink tidak dikemas: {path}")
            if any(part in {"__pycache__", ".pytest_cache", ".git"} for part in path.parts):
                continue
            if path.suffix in {".pyc", ".pyo"}:
                continue
            relative = path.relative_to(source) if source.is_dir() else Path()
            arcname = (archive_root / relative).as_posix()
            if arcname in seen:
                raise ValueError(f"Nama ganda dalam ZIP: {arcname}")
            seen.add(arcname)
            files.append((path, arcname))
    return sorted(files, key=lambda item: item[1])


def build_zip(destination: Path, sources: list[tuple[Path, Path]]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    files = expand_sources(sources)
    print(f"Membuat {destination.name}: {len(files)} berkas", flush=True)
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        partial.unlink()
    try:
        with zipfile.ZipFile(
            partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1,
            allowZip64=True,
        ) as archive:
            for path, arcname in files:
                digest = hashlib.sha256()
                with path.open("rb") as source, archive.open(arcname, "w", force_zip64=True) as target:
                    for block in iter(lambda: source.read(CHUNK), b""):
                        target.write(block)
                        digest.update(block)
                records.append({"path": arcname, "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
        with zipfile.ZipFile(partial) as archive:
            bad_file = archive.testzip()
            if bad_file is not None:
                raise ValueError(f"ZIP gagal pemeriksaan CRC: {bad_file}")
            if len(archive.namelist()) != len(records):
                raise ValueError(f"Jumlah berkas ZIP tidak sesuai: {destination}")
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return records


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output == REPO or REPO in output.parents:
        parser.error("Folder paket harus berada di luar repository agar tidak masuk ZIP sumber.")
    output.mkdir(parents=True, exist_ok=True)

    code_items = [
        "src", "scripts", "configs", "tests", "third_party", "docs", "notebooks",
        ".gitignore", ".gitattributes", "README.md", "pyproject.toml",
        "pyrightconfig.json", "requirements.txt", "requirements-data.txt",
    ]
    model_sources = [(REPO / "data/processed/ipo_before_2015", Path("data/processed/ipo_before_2015"))]
    model_sources.extend(
        (REPO / f"artifacts/checkpoints/{name}/epoch_200.pt",
         Path(f"artifacts/checkpoints/{name}/epoch_200.pt"))
        for name in ("id_100", "us_100", "us_200")
    )
    volatility_names = (
        "volatility21_id100_20261207_152418",
        "volatility_multiseed_lstm_20261220_194446_505768Z",
        "volatility_xgboost",
    )
    volatility_sources = [
        (REPO / "artifacts/results/downstream" / name,
         Path("artifacts/results/downstream") / name)
        for name in volatility_names
    ]
    specifications = [
        ("01_kode_penelitian.zip", [(REPO / name, Path(name)) for name in code_items]),
        ("02_data_id100_lengkap.zip", [(WORKSPACE / "DATASET_SIDANG_ID100_LENGKAP", Path("DATASET_SIDANG_ID100_LENGKAP"))]),
        ("03_data_us100_us200_lengkap.zip", [(WORKSPACE / "DATASET_SIDANG_US100_US200_LENGKAP", Path("DATASET_SIDANG_US100_US200_LENGKAP"))]),
        ("04_data_model_dan_checkpoint.zip", model_sources),
        ("05_hasil_volatilitas_id100.zip", volatility_sources),
        ("06_hasil_analisis_dokumen.zip", [(REPO / "outputs", Path("outputs"))]),
    ]
    file_manifest: dict[str, list[dict[str, object]]] = {}
    package_manifest: dict[str, object] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository_commit": git_commit(),
        "note": "Paket snapshot berkas lokal; commit tidak mencakup perubahan yang belum di-commit.",
        "packages": [],
    }
    for name, sources in specifications:
        archive_path = output / name
        records = build_zip(archive_path, sources)
        file_manifest[name] = records
        package_manifest["packages"].append({
            "name": name,
            "files": len(records),
            "bytes": archive_path.stat().st_size,
            "sha256": sha256_file(archive_path),
            "crc_check": "passed",
        })
        print(f"Terverifikasi: {name}", flush=True)
    (output / "manifest_berkas.json").write_text(
        json.dumps(file_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "manifest_paket.json").write_text(
        json.dumps(package_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Selesai: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
