"""ID100 component ablations, independent OHLCV head input, and artifact integrity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from jepa_skripsi.data.normalize import normalize_feature_tensor
from jepa_skripsi.data.yahoo import read_ohlcv_csv
from .windows import ForecastWindowDataset


SOURCES = ("jepa_id_100", "jepa_us_100", "jepa_us_200")
VARIANTS = {
    "no_cls": (False, True, True, 28, "components"),
    "no_latest": (True, False, True, 28, "components"),
    "no_ticker": (True, True, False, 28, "components"),
    "ohlcv_head": (True, True, True, 5, "features"),
    "ticker_only": (False, False, True, 28, "ticker"),
}


def experiment_matrix(sources: list[str], groups: list[str] | None = None) -> list[dict]:
    if not sources or len(sources) != len(set(sources)) or not set(sources) <= set(SOURCES):
        raise ValueError("Select unique pretrained sources from ID100, US100, US200.")
    groups = groups or ["components", "features", "ticker"]
    if not set(groups) <= {"components", "features", "ticker"}:
        raise ValueError("Unknown ablation group.")
    jobs = []
    for variant, (market, latest, ticker, width, group) in VARIANTS.items():
        if group not in groups:
            continue
        combinations = [(s, "full_finetune") for s in sources] if market else []
        combinations += [("jepa_id_100" if market else "none", "random_initialization")]
        for source, method in combinations:
            label = source if method == "full_finetune" else "random"
            jobs.append(dict(
                run_name=f"id100_{variant}_{label}_seed42", variant=variant, group=group,
                backbone=source, method=method, use_market=market, use_latest=latest,
                use_ticker=ticker, latest_feature_dim=width,
            ))
    return jobs


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tree_fingerprint(root: Path) -> str:
    return fingerprint({p.relative_to(root).as_posix(): sha256(p)
                        for p in sorted(root.rglob("*")) if p.is_file()})


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class DirectFeatureDataset:
    """Wrap the original windows without changing origins, targets, or masks."""
    def __init__(self, dataset, values: np.ndarray):
        self.dataset = dataset
        self.values = values

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = dict(self.dataset[index])
        sample["latest_features"] = self.values[int(self.dataset.origins[index])].copy()
        return sample


def load_ablation_cache(dataset_dir: Path) -> dict:
    """Load the unchanged compact panel once, avoiding repeated chunk decompression."""
    import zarr
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    dates = pd.DatetimeIndex(pd.read_csv(dataset_dir / "dates.csv", parse_dates=["Date"])["Date"])
    group = zarr.open_group(str(dataset_dir / "features.zarr"), mode="r")
    features, close, valid = (np.asarray(group[key][:]) for key in ("X", "Close", "asset_valid"))
    return {(21, split): ForecastWindowDataset(features, close, valid, dates,
                manifest["splits"][key], key, 21, 100)
            for split, key in (("train", "train"), ("validation", "val"), ("test", "test"))}


def prepare_ohlcv(dataset_dir: Path, raw_dir: Path, output: Path) -> np.ndarray:
    """Normalize raw OHLCV with the original eligibility mask and train boundaries."""
    import zarr

    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    tickers = json.loads((dataset_dir / "tickers.json").read_text(encoding="utf-8"))
    dates = pd.DatetimeIndex(pd.read_csv(dataset_dir / "dates.csv", parse_dates=["Date"])["Date"])
    z = zarr.open_group(str(dataset_dir / "features.zarr"), mode="r")
    valid = np.asarray(z["asset_valid"][:], dtype=bool)
    close = np.asarray(z["Close"][:], dtype=np.float64)
    values = np.full((*valid.shape, 5), np.nan, dtype=np.float64)
    source_hashes = {}
    for index, ticker in enumerate(tickers):
        path = raw_dir / f"{ticker}.csv"
        source_hashes[ticker] = sha256(path)
        frame = read_ohlcv_csv(path)
        if frame.index.has_duplicates:
            raise ValueError(f"CONFLICT: duplicate dates for {ticker}")
        aligned = frame.reindex(dates)
        bars = aligned[["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=np.float64)
        available = (np.isfinite(bars).all(axis=1) & (bars[:, :4] > 0).all(axis=1)
                     & (bars[:, 4] >= 0) & (bars[:, 1] >= bars[:, 2]))
        if np.any(valid[:, index] & ~available):
            raise ValueError(f"CONFLICT: missing/invalid OHLCV on required input dates for {ticker}")
        c = close[:, index]
        compare = np.isfinite(c) & (c > 0)
        if not np.isfinite(bars[compare, 3]).all() or not np.allclose(c[compare], bars[compare, 3], rtol=1e-6, atol=1e-6):
            raise ValueError(f"CONFLICT: Close differs from frozen processed data for {ticker}")
        values[valid[:, index], index] = bars[valid[:, index]]
    train = manifest["splits"]["train"]
    normalized, stats = normalize_feature_tensor(values, dates, train["start_date"], train["end_date"])
    if not np.isfinite(normalized[valid]).all():
        raise ValueError("Nonfinite OHLCV after normalization on valid inputs.")
    normalized = np.nan_to_num(normalized, nan=0.0).astype(np.float32)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "ohlcv_head.npy", normalized)
    atomic_json(output / "ohlcv_normalization.json", stats)
    atomic_json(output / "ohlcv_sources.json", dict(
        status="VERIFIED", definition="OHLCV direct head only; backbone remains 28 features",
        feature_names=["Open", "High", "Low", "Close", "Volume"], raw_sha256=source_hashes,
        tickers=tickers, shape=list(normalized.shape),
        date_start=str(dates[0].date()), date_end=str(dates[-1].date()),
        processed_fingerprint=tree_fingerprint(dataset_dir),
        values_sha256=sha256(output / "ohlcv_head.npy"),
    ))
    return normalized


def verify_alignment(reference: Path, candidate: Path) -> None:
    with np.load(reference, allow_pickle=False) as left, np.load(candidate, allow_pickle=False) as right:
        for key in ("targets", "target_mask", "origin_dates", "tickers"):
            if key not in left or key not in right:
                raise ValueError(f"CONFLICT: missing prediction field {key}")
            a, b = left[key], right[key]
            equal = np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fc" else np.array_equal(a, b)
            if not equal:
                raise ValueError(f"CONFLICT: prediction alignment differs in {key}")


def completed_files(run_dir: Path) -> dict[str, str]:
    return {p.name: sha256(p) for p in sorted(run_dir.iterdir())
            if p.is_file() and p.name != "complete.json" and not p.name.endswith(".tmp")}


def verify_completed(run_dir: Path, signature: str) -> bool:
    marker = run_dir / "complete.json"
    if not marker.exists():
        return False
    state = json.loads(marker.read_text(encoding="utf-8"))
    if state.get("signature") != signature or state.get("files") != completed_files(run_dir):
        raise ValueError(f"CONFLICT: completed run changed: {run_dir.name}")
    return True


def archive_results(root: Path, destination: Path) -> Path:
    """Atomic ZIP snapshot; destination must be outside the archived directory."""
    if root.resolve() == destination.resolve() or root.resolve() in destination.resolve().parents:
        raise ValueError("Archive must be outside result directory.")
    temporary = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.name.endswith(".tmp"):
                archive.write(path, root.name + "/" + path.relative_to(root).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Archive CRC failed: {bad}")
    temporary.replace(destination)
    return destination
