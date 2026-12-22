#!/usr/bin/env python3
"""Build appendix-ready figures and auditable tables from research artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr


ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = ROOT.parent
OUTPUT = ROOT / "outputs" / "lampiran_package"
DELIVERY = WORKSPACE / "dokumentasi_revisi_skripsi" / "LAMPIRAN_PACKAGE"
HORIZONS = (1, 21, 42, 63, 100)
CASE_TICKERS = ("BBRI.JK", "PGAS.JK", "ANTM.JK")
MODELS = {
    "Zero-Return": "id_100_context_21_none_zero_return_baseline_labels_na",
    "Random": "id_100_context_21_jepa_id_100_random_initialization_labels_1",
    "ID100-FT": "id_100_context_21_jepa_id_100_full_finetune_labels_1",
    "US100-FT": "id_100_context_21_jepa_us_100_full_finetune_labels_1",
}
COLORS = {
    "Aktual": "#111111",
    "Zero-Return": "#6B7280",
    "Random": "#7E3FA1",
    "ID100-FT": "#1F77B4",
    "US100-FT": "#9A4D0F",
}
LINESTYLES = {
    "Aktual": "-",
    "Zero-Return": ":",
    "Random": "-.",
    "ID100-FT": "--",
    "US100-FT": "-",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md_table(frame: pd.DataFrame, digits: int = 6) -> str:
    def render(value):
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.{digits}f}"
        return str(value)

    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(render(value) for value in row) + " |")
    return "\n".join(lines)


def safe_reset(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for child in directory.iterdir():
        if child.name == "scripts":
            continue
        if child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)


def metric_record(actual, predicted, valid) -> dict[str, float | int]:
    error = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    values = error[valid]
    return {
        "n_valid": int(values.size),
        "sum_abs": float(np.abs(values).sum(dtype=np.float64)),
        "sum_sq": float(np.square(values).sum(dtype=np.float64)),
        "mae": float(np.abs(values).mean(dtype=np.float64)),
        "rmse": float(np.sqrt(np.square(values).mean(dtype=np.float64))),
    }


def main() -> int:
    safe_reset(OUTPUT)
    figures = OUTPUT / "figures"
    tables = OUTPUT / "tables"
    markdown = tables / "markdown"
    figure_data = OUTPUT / "figure_data"
    reports = OUTPUT / "reports"
    for directory in (figures, tables, markdown, figure_data, reports):
        directory.mkdir(parents=True, exist_ok=True)

    run_root = ROOT / "artifacts" / "results" / "downstream" / "id_100"
    sources: dict[str, dict[str, object]] = {}
    source_manifest: list[dict[str, object]] = []
    for display_name, directory_name in MODELS.items():
        run_dir = run_root / directory_name
        prediction_path = run_dir / "predictions.npz"
        metadata_path = run_dir / "metadata.json"
        if not prediction_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(run_dir)
        arrays = np.load(prediction_path, allow_pickle=False)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        sources[display_name] = {"arrays": arrays, "metadata": metadata, "path": run_dir}
        for path, role in ((prediction_path, "prediksi sumber"), (metadata_path, "metadata run")):
            source_manifest.append(
                {
                    "artifact": display_name,
                    "role": role,
                    "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "format": path.suffix.lstrip(".").upper(),
                    "status": "VERIFIED",
                    "sha256": sha256_file(path),
                }
            )

    reference = sources["Zero-Return"]["arrays"]
    common_keys = ("targets", "target_mask", "base_close", "future_close", "actual_prices", "origin_dates", "tickers")
    alignment_checks = []
    for name, source in sources.items():
        arrays = source["arrays"]
        metadata = source["metadata"]
        if tuple(arrays["predictions"].shape) != (516, 100, 100):
            raise RuntimeError(f"Unexpected prediction shape for {name}: {arrays['predictions'].shape}")
        if metadata.get("seed") != 42 or metadata.get("context_length") != 21:
            raise RuntimeError(f"Unexpected seed/context for {name}")
        for key in common_keys:
            left = arrays[key]
            right = reference[key]
            if left.dtype.kind in "fc":
                equal = np.array_equal(left, right, equal_nan=True)
            else:
                equal = np.array_equal(left, right)
            if not equal:
                raise RuntimeError(f"Support mismatch: {name} key={key}")
        alignment_checks.append(
            {
                "model": name,
                "shape": "516 x 100 x 100",
                "seed": metadata.get("seed"),
                "context_length": metadata.get("context_length"),
                "n_valid": int(arrays["target_mask"].sum()),
                "first_origin": str(arrays["origin_dates"][0]),
                "last_origin": str(arrays["origin_dates"][-1]),
                "support_equal_to_zero_return": True,
            }
        )
    pd.DataFrame(alignment_checks).to_csv(tables / "source_alignment.csv", index=False)

    tickers = reference["tickers"].astype(str)
    ticker_index = {ticker: index for index, ticker in enumerate(tickers)}
    for ticker in CASE_TICKERS:
        if ticker not in ticker_index:
            raise RuntimeError(f"Ticker not present: {ticker}")
    dates = pd.to_datetime(reference["origin_dates"].astype(str))

    visual_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    for ticker in CASE_TICKERS:
        j = ticker_index[ticker]
        for horizon in HORIZONS:
            h = horizon - 1
            valid = reference["target_mask"][:, j, h].astype(bool)
            actual_price = reference["actual_prices"][:, j, h]
            actual_return = reference["targets"][:, j, h]
            for model, source in sources.items():
                arrays = source["arrays"]
                price_stats = metric_record(actual_price, arrays["predicted_prices"][:, j, h], valid)
                return_stats = metric_record(actual_return, arrays["predictions"][:, j, h], valid)
                metric_rows.append(
                    {
                        "ticker": ticker,
                        "horizon": horizon,
                        "model": model,
                        "seed": 42,
                        "currency": "IDR",
                        **{f"price_{key}": value for key, value in price_stats.items()},
                        **{f"return_{key}": value for key, value in return_stats.items()},
                    }
                )
                for date, is_valid, actual_p, predicted_p, actual_r, predicted_r in zip(
                    dates,
                    valid,
                    actual_price,
                    arrays["predicted_prices"][:, j, h],
                    actual_return,
                    arrays["predictions"][:, j, h],
                ):
                    if is_valid:
                        visual_rows.append(
                            {
                                "origin_date": date.date().isoformat(),
                                "ticker": ticker,
                                "horizon": horizon,
                                "model": model,
                                "actual_price": float(actual_p),
                                "predicted_price": float(predicted_p),
                                "actual_cumulative_log_return": float(actual_r),
                                "predicted_cumulative_log_return": float(predicted_r),
                                "target_valid": True,
                            }
                        )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(tables / "errors_selected_stocks_long.csv", index=False, float_format="%.17g")
    visual_data_frame = pd.DataFrame(visual_rows)
    visual_data_frame.to_csv(figure_data / "forecast_examples_all_horizons.csv", index=False, float_format="%.17g")

    def wide_metric(column: str) -> pd.DataFrame:
        result = metrics.pivot(index=["ticker", "horizon"], columns="model", values=column).reset_index()
        result.columns.name = None
        return result[["ticker", "horizon", *MODELS.keys()]]

    price_mae = wide_metric("price_mae")
    price_rmse = wide_metric("price_rmse")
    return_mae = wide_metric("return_mae")
    return_rmse = wide_metric("return_rmse")
    for filename, frame in (
        ("table_price_mae.csv", price_mae),
        ("table_price_rmse.csv", price_rmse),
        ("table_return_mae.csv", return_mae),
        ("table_return_rmse.csv", return_rmse),
    ):
        frame.to_csv(tables / filename, index=False, float_format="%.17g")
        (markdown / filename.replace(".csv", ".md")).write_text(md_table(frame), encoding="utf-8")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
        }
    )
    for figure_number, horizon in enumerate(HORIZONS, start=1):
        fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.2), sharex=True)
        for axis, ticker in zip(axes, CASE_TICKERS):
            j = ticker_index[ticker]
            h = horizon - 1
            valid = reference["target_mask"][:, j, h].astype(bool)
            plot_dates = dates[valid]
            axis.plot(
                plot_dates,
                reference["actual_prices"][:, j, h][valid],
                color=COLORS["Aktual"],
                linestyle=LINESTYLES["Aktual"],
                linewidth=1.25,
                label="Aktual",
                zorder=5,
            )
            for model, source in sources.items():
                axis.plot(
                    plot_dates,
                    source["arrays"]["predicted_prices"][:, j, h][valid],
                    color=COLORS[model],
                    linestyle=LINESTYLES[model],
                    linewidth=0.95,
                    label=model,
                    alpha=0.96,
                )
            axis.set_title(ticker, loc="left", fontweight="bold")
            axis.set_ylabel("Harga (IDR)")
            axis.grid(axis="y", color="#D1D5DB", linewidth=0.5, alpha=0.65)
            axis.spines[["top", "right"]].set_visible(False)
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axes[-1].set_xlabel("Tanggal acuan")
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        for label in axes[-1].get_xticklabels():
            label.set_rotation(25)
            label.set_ha("right")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.975))
        fig.suptitle(f"Harga aktual dan hasil peramalan pada H{horizon}", y=0.925, fontsize=12, fontweight="bold")
        fig.text(
            0.5,
            0.012,
            f"Seed 42; context window 21; harga aktual berada {horizon} sesi setelah tanggal acuan.",
            ha="center",
            fontsize=7.5,
            color="#374151",
        )
        fig.tight_layout(rect=(0, 0.035, 1, 0.865), h_pad=1.0)
        output_path = figures / f"Gambar_A{figure_number}_Harga_Aktual_Prediksi_H{horizon}.png"
        fig.savefig(output_path, dpi=300, facecolor="white")
        plt.close(fig)

    processed = ROOT / "data" / "processed" / "ipo_before_2015" / "id_100"
    feature_names = json.loads((processed / "feature_names.json").read_text(encoding="utf-8"))
    ticker_order = json.loads((processed / "tickers.json").read_text(encoding="utf-8"))
    date_series = pd.to_datetime(pd.read_csv(processed / "dates.csv")["Date"])
    manifest = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))
    group = zarr.open_group(processed / "features.zarr", mode="r")
    first_ten = ticker_order[:10]
    train_end = int(manifest["splits"]["train"]["end_idx"])
    valid_first_ten = np.asarray(group["asset_valid"][:train_end, :10]).all(axis=1)
    valid_indices = np.flatnonzero(valid_first_ten)
    if not len(valid_indices):
        raise RuntimeError("No train date has all first ten assets valid.")
    sample_index = int(valid_indices[-1])
    sample_date = date_series.iloc[sample_index]
    x_sample = np.asarray(group["X"][sample_index, :10, :], dtype=np.float64)
    valid_sample = np.asarray(group["asset_valid"][sample_index, :10], dtype=bool)
    if x_sample.shape != (10, 28) or not np.isfinite(x_sample).all() or not valid_sample.all():
        raise RuntimeError("Invalid 28-feature sample.")

    feature_frame = pd.DataFrame(x_sample, columns=feature_names)
    feature_frame.insert(0, "asset_valid", valid_sample)
    feature_frame.insert(0, "ticker", first_ten)
    feature_frame.insert(0, "date", sample_date.date().isoformat())
    feature_frame.to_csv(tables / "sample_28_features_10_stocks.csv", index=False, float_format="%.17g")
    feature_a = feature_frame[["date", "ticker", "asset_valid", *feature_names[:14]]]
    feature_b = feature_frame[["date", "ticker", "asset_valid", *feature_names[14:]]]
    for name, frame in (("sample_features_01_14", feature_a), ("sample_features_15_28", feature_b)):
        frame.to_csv(tables / f"{name}.csv", index=False, float_format="%.17g")
        (markdown / f"{name}.md").write_text(md_table(frame, digits=6), encoding="utf-8")

    raw_rows = []
    raw_root = ROOT / "data" / "raw_with_warmup" / "id"
    for ticker in first_ten:
        raw_path = raw_root / f"{ticker}.csv"
        raw = pd.read_csv(raw_path)
        row = raw.loc[pd.to_datetime(raw["Date"]).eq(sample_date)]
        if len(row) != 1:
            raise RuntimeError(f"Raw OHLCV row not uniquely found: {ticker}, {sample_date}")
        source_row = row.iloc[0]
        raw_rows.append(
            {
                "date": sample_date.date().isoformat(),
                "ticker": ticker,
                "Open": float(source_row["Open"]),
                "High": float(source_row["High"]),
                "Low": float(source_row["Low"]),
                "Close": float(source_row["Close"]),
                "Volume": float(source_row["Volume"]),
                "asset_valid": True,
            }
        )
        source_manifest.append(
            {
                "artifact": ticker,
                "role": "OHLCV mentah untuk tabel contoh",
                "path": str(raw_path.relative_to(ROOT)).replace("\\", "/"),
                "format": "CSV",
                "status": "VERIFIED",
                "sha256": sha256_file(raw_path),
            }
        )
    raw_frame = pd.DataFrame(raw_rows)
    raw_frame.to_csv(tables / "sample_ohlcv_10_stocks.csv", index=False, float_format="%.17g")
    (markdown / "sample_ohlcv_10_stocks.md").write_text(md_table(raw_frame, digits=4), encoding="utf-8")

    sample_prediction_rows = []
    sample_origin_index = 0
    for ticker in CASE_TICKERS:
        j = ticker_index[ticker]
        for horizon in HORIZONS:
            h = horizon - 1
            if not reference["target_mask"][sample_origin_index, j, h]:
                continue
            row = {
                "origin_date": str(reference["origin_dates"][sample_origin_index]),
                "ticker": ticker,
                "horizon": horizon,
                "actual_return": float(reference["targets"][sample_origin_index, j, h]),
                "actual_price": float(reference["actual_prices"][sample_origin_index, j, h]),
            }
            for model, source in sources.items():
                key = model.lower().replace("-", "_")
                row[f"{key}_predicted_return"] = float(source["arrays"]["predictions"][sample_origin_index, j, h])
                row[f"{key}_predicted_price"] = float(source["arrays"]["predicted_prices"][sample_origin_index, j, h])
            sample_prediction_rows.append(row)
    prediction_sample = pd.DataFrame(sample_prediction_rows).head(10)
    prediction_sample.to_csv(tables / "sample_predictions_10_rows.csv", index=False, float_format="%.17g")
    (markdown / "sample_predictions_10_rows.md").write_text(md_table(prediction_sample, digits=6), encoding="utf-8")

    for path, role in (
        (processed / "manifest.json", "definisi split"),
        (processed / "feature_names.json", "urutan 28 fitur"),
        (processed / "tickers.json", "urutan saham tensor"),
        (processed / "dates.csv", "kalender panel"),
    ):
        source_manifest.append(
            {
                "artifact": "ID-100 processed",
                "role": role,
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "format": path.suffix.lstrip(".").upper(),
                "status": "VERIFIED",
                "sha256": sha256_file(path),
            }
        )
    pd.DataFrame(source_manifest).to_csv(tables / "artifact_source_manifest.csv", index=False)
    (markdown / "artifact_source_manifest.md").write_text(md_table(pd.DataFrame(source_manifest), digits=6), encoding="utf-8")

    captions = pd.DataFrame(
        [
            {
                "figure": f"Gambar A.{index}",
                "file": f"Gambar_A{index}_Harga_Aktual_Prediksi_H{horizon}.png",
                "caption": f"Harga aktual dan hasil peramalan pada H{horizon} untuk tiga saham contoh ID-100",
                "note": f"Sumbu x menunjukkan tanggal acuan; harga aktual berada {horizon} sesi perdagangan setelah tanggal acuan. Seed 42.",
            }
            for index, horizon in enumerate(HORIZONS, start=1)
        ]
    )
    captions.to_csv(tables / "figure_captions.csv", index=False)

    readme = f"""# Paket Lampiran Skripsi

Paket ini dibangun langsung dari artefak prediksi ID-100 context 21, seed 42.

## Gambar

Lima gambar menyajikan H1, H21, H42, H63, dan H100. Setiap gambar memakai tiga saham contoh yang sudah tercantum pada naskah: BBRI.JK, PGAS.JK, dan ANTM.JK. Paket ini tidak menyimpulkan kembali dasar pemilihan ketiga saham tersebut.

Garis yang dibandingkan: Aktual, Zero-Return, Random, ID100-FT, dan US100-FT. Harga prediksi merupakan rekonstruksi dari prediksi cumulative log-return, bukan keluaran model harga yang terpisah.

## Tabel

- `errors_selected_stocks_long.csv`: angka presisi penuh untuk harga dan return.
- `table_price_mae.csv` dan `table_price_rmse.csv`: tabel siap-lampiran.
- `sample_ohlcv_10_stocks.csv`: sepuluh saham pertama dalam urutan tensor pada {sample_date.date().isoformat()}.
- `sample_28_features_10_stocks.csv`: 28 fitur final setelah normalisasi pada tanggal yang sama.
- `sample_features_01_14.csv` dan `sample_features_15_28.csv`: versi terpisah agar muat di Word.
- `sample_predictions_10_rows.csv`: contoh aktual dan prediksi.
- `artifact_source_manifest.csv`: lokasi sumber dan hash.

CSV menyimpan presisi penuh. Markdown membulatkan angka untuk penyajian. Tidak ada DOCX yang diubah.
"""
    (OUTPUT / "README.md").write_text(readme, encoding="utf-8")

    prompt = """# TUGAS AI - MASUKKAN PAKET LAMPIRAN KE SKRIPSI

Gunakan file dalam paket ini sebagai sumber kebenaran. Jangan menghitung ulang atau mengarang angka.

1. Lampiran A: masukkan lima PNG secara berurutan untuk H1, H21, H42, H63, dan H100. Gunakan caption dari `tables/figure_captions.csv`.
2. Setelah gambar, buat tabel MAE dan RMSE harga dari `table_price_mae.csv` serta `table_price_rmse.csv`.
3. Lampiran B: masukkan cuplikan OHLCV dan 28 fitur. Tabel 28 fitur harus dipecah menjadi fitur 1-14 dan 15-28; jangan memaksa 28 fitur dalam satu tabel portrait.
4. Lampiran C: buat indeks artefak ringkas dari `artifact_source_manifest.csv`. Jangan menempelkan seluruh data mentah.
5. Pertahankan format skripsi: Times New Roman, caption, margin, penomoran lampiran, dan tabel. Jangan mengubah Bab 1-7.
6. Nyatakan bahwa grafik memakai seed 42, context window 21, data uji yang sama, dan harga prediksi direkonstruksi dari cumulative log-return.
7. Jangan menyimpulkan dasar pemilihan BBRI.JK, PGAS.JK, dan ANTM.JK dari artefak paket ini. Ikuti redaksi final penulis.
8. Audit visual: tidak boleh ada tabel melewati margin, gambar terpotong, atau caption terpisah secara tidak wajar.
"""
    (OUTPUT / "PROMPT_AI_LAMPIRAN.md").write_text(prompt, encoding="utf-8")

    generated = []
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_file() and path.name not in {"lampiran_package_final.zip", "generated_manifest.csv"} and "__pycache__" not in path.parts:
            generated.append(
                {
                    "path": str(path.relative_to(OUTPUT)).replace("\\", "/"),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    pd.DataFrame(generated).to_csv(OUTPUT / "generated_manifest.csv", index=False)

    audit = {
        "status": "PASS",
        "models": list(MODELS),
        "horizons": list(HORIZONS),
        "tickers": list(CASE_TICKERS),
        "seed": 42,
        "context_length": 21,
        "origin_count": 516,
        "target_valid_count": int(reference["target_mask"].sum()),
        "feature_sample_date": sample_date.date().isoformat(),
        "feature_sample_tickers": first_ten,
        "checks": {
            "supports_equal": True,
            "actuals_equal": True,
            "feature_sample_shape": list(x_sample.shape),
            "feature_sample_all_finite": bool(np.isfinite(x_sample).all()),
            "feature_sample_all_valid": bool(valid_sample.all()),
            "excluded_or_imputed_feature_rows": 0,
        },
    }
    (reports / "validation.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = OUTPUT / "lampiran_package_final.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(OUTPUT.rglob("*")):
            if path.is_file() and path != zip_path and "__pycache__" not in path.parts:
                archive.write(path, arcname=str(path.relative_to(OUTPUT)).replace("\\", "/"))
    with zipfile.ZipFile(zip_path) as archive:
        bad_member = archive.testzip()
        names = archive.namelist()
    if bad_member is not None:
        raise RuntimeError(f"Corrupt ZIP member: {bad_member}")

    if DELIVERY.exists():
        shutil.rmtree(DELIVERY)
    shutil.copytree(OUTPUT, DELIVERY, ignore=shutil.ignore_patterns("scripts", "__pycache__"))
    delivery_zip = WORKSPACE / "dokumentasi_revisi_skripsi" / "LAMPIRAN_PACKAGE_FINAL.zip"
    shutil.copy2(zip_path, delivery_zip)
    print(json.dumps({**audit, "zip_members": len(names), "delivery_zip": str(delivery_zip)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
