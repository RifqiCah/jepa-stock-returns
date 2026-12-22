#!/usr/bin/env python3
"""Reproducible stationarity audit for the ID-100 and US-100 train panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import statsmodels
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, kpss


ALPHA = 0.05
MIN_OBSERVATIONS = 252
PANELS = {
    "ID-100": {"key": "id_100", "raw_market": "id"},
    "US-100": {"key": "us_100", "raw_market": "us"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def longest_consecutive_run(indices: list[int]) -> int:
    if not indices:
        return 0
    best = current = 1
    for previous, current_value in zip(indices, indices[1:]):
        if current_value == previous + 1:
            current += 1
        else:
            current = 1
        best = max(best, current)
    return best


def safe_autocorr(values: np.ndarray, lag: int) -> float:
    if len(values) <= lag:
        return math.nan
    return float(pd.Series(values).autocorr(lag=lag))


def run_adf(values: np.ndarray, *, maxlag: int | None) -> dict[str, object]:
    record: dict[str, object] = {
        "status": "error",
        "error": "",
        "statistic": math.nan,
        "pvalue": math.nan,
        "used_lag": math.nan,
        "nobs": math.nan,
        "critical_1pct": math.nan,
        "critical_5pct": math.nan,
        "critical_10pct": math.nan,
        "reject_nominal_5pct": False,
        "critical_decision_5pct": False,
    }
    try:
        statistic, pvalue, used_lag, nobs, critical, _ = adfuller(
            values, maxlag=maxlag, regression="c", autolag="AIC"
        )
        record.update(
            {
                "status": "ok",
                "statistic": float(statistic),
                "pvalue": float(pvalue),
                "used_lag": int(used_lag),
                "nobs": int(nobs),
                "critical_1pct": float(critical["1%"]),
                "critical_5pct": float(critical["5%"]),
                "critical_10pct": float(critical["10%"]),
                "reject_nominal_5pct": bool(pvalue < ALPHA),
                "critical_decision_5pct": bool(statistic < critical["5%"]),
            }
        )
    except Exception as exc:  # recorded for reproducibility
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def run_kpss(values: np.ndarray) -> dict[str, object]:
    record: dict[str, object] = {
        "status": "error",
        "error": "",
        "warning": "",
        "pvalue_status": "unknown",
        "statistic": math.nan,
        "pvalue": math.nan,
        "used_lag": math.nan,
        "critical_1pct": math.nan,
        "critical_2_5pct": math.nan,
        "critical_5pct": math.nan,
        "critical_10pct": math.nan,
        "reject_nominal_5pct": False,
        "critical_decision_5pct": False,
    }
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            statistic, pvalue, used_lag, critical = kpss(
                values, regression="c", nlags="auto"
            )
        warning_text = " | ".join(str(item.message) for item in caught)
        lowered = warning_text.lower()
        if "actual p-value is smaller" in lowered:
            pvalue_status = "upper_bound_reported_actual_smaller"
        elif "actual p-value is greater" in lowered:
            pvalue_status = "lower_bound_reported_actual_greater"
        else:
            pvalue_status = "interpolated_within_table"
        record.update(
            {
                "status": "ok",
                "warning": warning_text,
                "pvalue_status": pvalue_status,
                "statistic": float(statistic),
                "pvalue": float(pvalue),
                "used_lag": int(used_lag),
                "critical_1pct": float(critical["1%"]),
                "critical_2_5pct": float(critical["2.5%"]),
                "critical_5pct": float(critical["5%"]),
                "critical_10pct": float(critical["10%"]),
                "reject_nominal_5pct": bool(pvalue < ALPHA),
                "critical_decision_5pct": bool(statistic > critical["5%"]),
            }
        )
    except Exception as exc:  # recorded for reproducibility
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def apply_holm(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for test in ("adf", "kpss"):
        result[f"{test}_holm_reject_5pct"] = False
        result[f"{test}_holm_adjusted_pvalue"] = np.nan
        result[f"{test}_holm_certainty"] = "not_tested"
        for (panel, series_type), indices in result.groupby(
            ["panel", "series_type"], sort=True
        ).groups.items():
            usable = [idx for idx in indices if result.at[idx, f"{test}_status"] == "ok"]
            pvalues = result.loc[usable, f"{test}_pvalue"].astype(float).to_numpy()
            reject, adjusted, _, _ = multipletests(pvalues, alpha=ALPHA, method="holm")
            result.loc[usable, f"{test}_holm_reject_5pct"] = reject
            result.loc[usable, f"{test}_holm_adjusted_pvalue"] = adjusted
            if test == "adf":
                result.loc[usable, f"{test}_holm_certainty"] = "exact_from_reported_pvalues"
                continue
            group_has_lower_censoring = any(
                result.at[idx, "kpss_pvalue_status"]
                == "upper_bound_reported_actual_smaller"
                for idx in usable
            )
            for idx, rejected in zip(usable, reject):
                bound = result.at[idx, "kpss_pvalue_status"]
                if not group_has_lower_censoring:
                    certainty = "exact_from_reported_pvalues"
                elif rejected:
                    certainty = "confirmed_reject_using_reported_upper_bounds"
                elif bound == "lower_bound_reported_actual_greater":
                    certainty = "confirmed_nonreject_pvalue_above_table"
                else:
                    certainty = "inconclusive_due_to_censored_family_pvalues"
                result.at[idx, "kpss_holm_certainty"] = certainty
    return result


def joint_classification(adf_reject: bool, kpss_reject: bool) -> str:
    if adf_reject and not kpss_reject:
        return "Konsisten dengan stasioneritas level"
    if not adf_reject and kpss_reject:
        return "Konsisten dengan nonstasioneritas"
    if adf_reject and kpss_reject:
        return "Hasil bertentangan"
    return "Tidak konklusif"


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    rows = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.2f}" if "persentase" in column.lower() else f"{value:g}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_figures(per_stock: pd.DataFrame, summary: pd.DataFrame, joint: pd.DataFrame, figures: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})

    plot = summary.copy()
    plot["label"] = plot["jenis_uji"] + " " + plot["keputusan"]
    labels = ["ADF Nominal", "ADF Holm", "KPSS Nominal", "KPSS Holm"]
    display_labels = ["ADF Nominal", "ADF Holm", "KPSS Nominal", "KPSS Holm*"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True)
    for ax, series_type, title in zip(axes, ["log_price", "log_return"], ["Log harga", "Log-return harian"]):
        sub = plot[plot["jenis_deret"] == series_type]
        x = np.arange(len(labels))
        width = 0.34
        for offset, panel, color in [(-width / 2, "ID-100", "#1f77b4"), (width / 2, "US-100", "#d97706")]:
            vals = []
            for label in labels:
                row = sub[(sub["panel"] == panel) & (sub["label"] == label)]
                vals.append(float(row["persentase_penolakan"].iloc[0]) if len(row) else 0.0)
            ax.bar(x + offset, vals, width, label=panel, color=color)
        ax.set_title(title)
        ax.set_xticks(x, display_labels, rotation=30, ha="right")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Persentase penolakan (%)")
    axes[1].legend(frameon=False)
    fig.text(
        0.5,
        0.01,
        "*KPSS Holm memakai p-value yang dilaporkan; sebagian keputusan log harga tidak konklusif karena p-value tersensor.",
        ha="center",
        va="bottom",
        fontsize=7,
        color="black",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(figures / "stationarity_rejection_rates.png", dpi=300, facecolor="white")
    plt.close(fig)

    categories = [
        "Konsisten dengan stasioneritas level",
        "Konsisten dengan nonstasioneritas",
        "Hasil bertentangan",
        "Tidak konklusif",
    ]
    colors = ["#2a9d8f", "#e76f51", "#e9c46a", "#8d99ae"]
    bars = []
    names = []
    for panel in ("ID-100", "US-100"):
        for series_type in ("log_price", "log_return"):
            names.append(f"{panel}\n{'Log harga' if series_type == 'log_price' else 'Log-return'}")
            subset = joint[(joint["panel"] == panel) & (joint["jenis_deret"] == series_type)]
            mapping = dict(zip(subset["klasifikasi"], subset["jumlah_saham"]))
            bars.append([mapping.get(category, 0) for category in categories])
    bars_array = np.asarray(bars)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    left = np.zeros(len(names))
    for index, category in enumerate(categories):
        ax.barh(names, bars_array[:, index], left=left, label=category, color=colors[index])
        left += bars_array[:, index]
    ax.set_xlabel("Jumlah saham")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(figures / "stationarity_joint_classification.png", dpi=300, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.0))
    for row, series_type in enumerate(("log_price", "log_return")):
        for col, test in enumerate(("adf", "kpss")):
            ax = axes[row, col]
            values = [
                per_stock.loc[
                    (per_stock["panel"] == panel) & (per_stock["series_type"] == series_type),
                    f"{test}_statistic",
                ].dropna().to_numpy()
                for panel in ("ID-100", "US-100")
            ]
            boxes = ax.boxplot(values, tick_labels=["ID-100", "US-100"], patch_artist=True)
            for patch, color in zip(boxes["boxes"], ["#1f77b4", "#d97706"]):
                patch.set_facecolor(color)
                patch.set_alpha(0.65)
            ax.set_title(f"{test.upper()} — {'log harga' if series_type == 'log_price' else 'log-return'}")
            ax.set_ylabel("Statistik uji")
            ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "stationarity_statistic_distribution.png", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output_root.resolve()
    data_dir = output / "data"
    figures_dir = output / "figures"
    tables_dir = output / "tables"
    reports_dir = output / "reports"
    scripts_dir = output / "scripts"
    for path in (data_dir, figures_dir, tables_dir, reports_dir, scripts_dir):
        path.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc)
    logs = [f"Started UTC: {started.isoformat()}", f"Project root: {project}", f"Output root: {output}"]
    dataset_records: list[dict[str, object]] = []
    stock_rows: list[dict[str, object]] = []
    excluded_rows: list[dict[str, object]] = []
    descriptive_rows: list[dict[str, object]] = []
    audit: dict[str, object] = {
        "analysis_scope": "train-only ID-100 and US-100",
        "price_definition": "Yahoo Finance Close; auto_adjust=false; split-adjusted without dividends per configs/data.yaml",
        "series_definition": {
            "log_price": "ln(Close_t)",
            "log_return": "ln(Close_t)-ln(Close_previous_panel_session), only when both adjacent panel sessions are valid",
        },
        "missing_policy": "Use finite positive Close observations in the train split; do not impute; omit return pairs that cross a missing panel session and record their count.",
        "minimum_observations_design_rule": MIN_OBSERVATIONS,
        "panels": {},
        "source_files": {},
    }

    data_config = project / "configs" / "data.yaml"
    audit["source_files"][str(data_config.relative_to(project))] = sha256_file(data_config)

    for panel, config in PANELS.items():
        processed = project / "data" / "processed" / "ipo_before_2015" / config["key"]
        manifest_path = processed / "manifest.json"
        tickers_path = processed / "tickers.json"
        dates_path = processed / "dates.csv"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tickers = json.loads(tickers_path.read_text(encoding="utf-8"))
        dates = pd.to_datetime(pd.read_csv(dates_path)["Date"])
        train = manifest["splits"]["train"]
        train_start = pd.Timestamp(train["start_date"])
        train_end = pd.Timestamp(train["end_date"])
        calendar = pd.DatetimeIndex(dates[(dates >= train_start) & (dates <= train_end)])
        calendar_map = {date: index for index, date in enumerate(calendar)}
        raw_dir = project / "data" / "raw_with_warmup" / config["raw_market"]
        audit["source_files"][str(manifest_path.relative_to(project))] = sha256_file(manifest_path)
        audit["source_files"][str(tickers_path.relative_to(project))] = sha256_file(tickers_path)
        audit["source_files"][str(dates_path.relative_to(project))] = sha256_file(dates_path)
        audit["panels"][panel] = {
            "ticker_count": len(tickers),
            "ticker_unique_count": len(set(tickers)),
            "train_start": train_start.date().isoformat(),
            "train_end": train_end.date().isoformat(),
            "panel_train_days": len(calendar),
            "raw_directory": str(raw_dir.relative_to(project)),
            "processed_directory": str(processed.relative_to(project)),
        }
        print(f"Processing {panel}: {len(tickers)} tickers, {len(calendar)} train dates", flush=True)

        for ticker_index, ticker in enumerate(tickers, start=1):
            raw_path = raw_dir / f"{ticker}.csv"
            if not raw_path.is_file():
                excluded_rows.append({"panel": panel, "ticker": ticker, "reason": "raw_file_missing", "n_valid": 0})
                continue
            frame = pd.read_csv(raw_path)
            required = {"Date", "Close"}
            if not required.issubset(frame.columns):
                excluded_rows.append({"panel": panel, "ticker": ticker, "reason": "Date_or_Close_missing", "n_valid": 0})
                continue
            frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
            duplicate_dates = int(frame["Date"].duplicated().sum())
            frame = frame.drop_duplicates("Date", keep="first").sort_values("Date")
            frame = frame[(frame["Date"] >= train_start) & (frame["Date"] <= train_end)].copy()
            close_numeric = pd.to_numeric(frame["Close"], errors="coerce")
            valid_mask = np.isfinite(close_numeric) & (close_numeric > 0) & frame["Date"].notna()
            invalid_close_count = int((~valid_mask).sum())
            valid = frame.loc[valid_mask, ["Date"]].copy()
            valid["Close"] = close_numeric.loc[valid_mask].astype(float)
            valid = valid[valid["Date"].isin(calendar)]
            positions = [calendar_map[value] for value in valid["Date"]]
            adjacent_pair_mask = np.diff(positions) == 1
            gap_returns = int((~adjacent_pair_mask).sum())
            longest_run = longest_consecutive_run(positions)
            n_valid = len(valid)
            record = {
                "panel": panel,
                "ticker": ticker,
                "raw_path": str(raw_path.relative_to(project)),
                "train_start": train_start.date().isoformat(),
                "train_end": train_end.date().isoformat(),
                "panel_train_days": len(calendar),
                "raw_train_rows": len(frame),
                "valid_close_observations": n_valid,
                "missing_panel_dates": len(calendar) - n_valid,
                "invalid_close_rows": invalid_close_count,
                "duplicate_dates": duplicate_dates,
                "gap_spanning_returns": gap_returns,
                "valid_daily_return_observations": int(adjacent_pair_mask.sum()),
                "longest_consecutive_panel_run": longest_run,
                "first_valid_date": valid["Date"].min().date().isoformat() if n_valid else "",
                "last_valid_date": valid["Date"].max().date().isoformat() if n_valid else "",
                "raw_sha256": sha256_file(raw_path),
            }
            dataset_records.append(record)
            if n_valid < MIN_OBSERVATIONS:
                excluded_rows.append({"panel": panel, "ticker": ticker, "reason": f"valid_observations_below_{MIN_OBSERVATIONS}", "n_valid": n_valid})
                continue

            log_price = np.log(valid["Close"].to_numpy(dtype=float))
            # A return is called daily only when its two closes occupy adjacent
            # sessions in the official panel calendar. No value is imputed.
            log_return = np.diff(log_price)[adjacent_pair_mask]
            descriptive_rows.append(
                {
                    "panel": panel,
                    "ticker": ticker,
                    "n_log_price": len(log_price),
                    "n_log_return": len(log_return),
                    "return_mean": float(np.mean(log_return)),
                    "return_median": float(np.median(log_return)),
                    "return_std_ddof1": float(np.std(log_return, ddof=1)),
                    "return_acf_lag1": safe_autocorr(log_return, 1),
                    "absolute_return_acf_lag1": safe_autocorr(np.abs(log_return), 1),
                    "absolute_return_acf_lag5": safe_autocorr(np.abs(log_return), 5),
                    "absolute_return_acf_lag21": safe_autocorr(np.abs(log_return), 21),
                }
            )
            for series_type, values in (("log_price", log_price), ("log_return", log_return)):
                adf_main = run_adf(values, maxlag=None)
                adf_sensitivity = run_adf(values, maxlag=12)
                kpss_main = run_kpss(values)
                row: dict[str, object] = {
                    "panel": panel,
                    "ticker": ticker,
                    "series_type": series_type,
                    "n_input": len(values),
                    "first_valid_date": record["first_valid_date"],
                    "last_valid_date": record["last_valid_date"],
                }
                for prefix, result in (("adf", adf_main), ("adf_maxlag12", adf_sensitivity), ("kpss", kpss_main)):
                    for key, value in result.items():
                        row[f"{prefix}_{key}"] = value
                stock_rows.append(row)
            if ticker_index % 20 == 0 or ticker_index == len(tickers):
                print(f"  {panel}: {ticker_index}/{len(tickers)}", flush=True)

    per_stock = apply_holm(pd.DataFrame(stock_rows))
    per_stock["joint_classification_nominal"] = [
        joint_classification(bool(a), bool(k))
        for a, k in zip(per_stock["adf_reject_nominal_5pct"], per_stock["kpss_reject_nominal_5pct"])
    ]
    per_stock.to_csv(data_dir / "stationarity_per_stock.csv", index=False, float_format="%.17g")
    pd.DataFrame(dataset_records).to_csv(data_dir / "dataset_observation_audit.csv", index=False)
    pd.DataFrame(descriptive_rows).to_csv(data_dir / "descriptive_per_stock.csv", index=False, float_format="%.17g")
    excluded_columns = ["panel", "ticker", "reason", "n_valid"]
    pd.DataFrame(excluded_rows, columns=excluded_columns).to_csv(data_dir / "excluded_stocks.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    for panel in PANELS:
        for series_type in ("log_price", "log_return"):
            subset = per_stock[(per_stock["panel"] == panel) & (per_stock["series_type"] == series_type)]
            for test in ("adf", "kpss"):
                ok = subset[subset[f"{test}_status"] == "ok"]
                nominal = int(ok[f"{test}_reject_nominal_5pct"].sum())
                holm = int(ok[f"{test}_holm_reject_5pct"].sum())
                limit_count = int((ok.get("kpss_pvalue_status", pd.Series(index=ok.index, dtype=str)) != "interpolated_within_table").sum()) if test == "kpss" else 0
                if test == "kpss":
                    certainty_counts = ok["kpss_holm_certainty"].value_counts()
                    inconclusive_count = int(
                        certainty_counts.get(
                            "inconclusive_due_to_censored_family_pvalues", 0
                        )
                    )
                    if limit_count and inconclusive_count:
                        holm_limit = (
                            "reported-bound calculation; "
                            f"inconclusive={inconclusive_count}; "
                            "inspect kpss_holm_certainty"
                        )
                    elif limit_count:
                        holm_limit = (
                            "boundary p-values present; Holm decisions remain "
                            "determinate; inspect kpss_holm_certainty"
                        )
                    else:
                        holm_limit = "none"
                else:
                    holm_limit = "none"
                for decision, count in (("Nominal", nominal), ("Holm", holm)):
                    summary_rows.append(
                        {
                            "panel": panel,
                            "jenis_deret": series_type,
                            "jenis_uji": test.upper(),
                            "keputusan": decision,
                            "jumlah_saham_diuji": len(ok),
                            "jumlah_penolakan": count,
                            "persentase_penolakan": 100.0 * count / len(ok) if len(ok) else math.nan,
                            "jumlah_pvalue_terbatas": limit_count,
                            "status_keterbatasan_holm": holm_limit,
                        }
                    )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(data_dir / "stationarity_summary.csv", index=False, float_format="%.17g")

    joint = (
        per_stock.groupby(["panel", "series_type", "joint_classification_nominal"], observed=True)
        .size()
        .rename("jumlah_saham")
        .reset_index()
        .rename(columns={"series_type": "jenis_deret", "joint_classification_nominal": "klasifikasi"})
    )
    joint["persentase"] = joint["jumlah_saham"] / 100.0 * 100.0
    joint.to_csv(data_dir / "stationarity_joint_summary.csv", index=False, float_format="%.17g")

    sensitivity_rows = []
    for panel in PANELS:
        for series_type in ("log_price", "log_return"):
            sub = per_stock[(per_stock["panel"] == panel) & (per_stock["series_type"] == series_type)]
            changed = sub["adf_reject_nominal_5pct"] != sub["adf_maxlag12_reject_nominal_5pct"]
            sensitivity_rows.append(
                {
                    "panel": panel,
                    "jenis_deret": series_type,
                    "jumlah_saham": len(sub),
                    "penolakan_adf_default": int(sub["adf_reject_nominal_5pct"].sum()),
                    "penolakan_adf_maxlag12": int(sub["adf_maxlag12_reject_nominal_5pct"].sum()),
                    "keputusan_berubah": int(changed.sum()),
                }
            )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(data_dir / "stationarity_sensitivity_summary.csv", index=False)

    descriptive = pd.DataFrame(descriptive_rows)
    descriptive_summary = descriptive.groupby("panel").agg(
        ticker_count=("ticker", "count"),
        return_mean_cross_ticker=("return_mean", "mean"),
        return_median_cross_ticker=("return_median", "median"),
        return_std_median_cross_ticker=("return_std_ddof1", "median"),
        return_acf_lag1_median=("return_acf_lag1", "median"),
        absolute_return_acf_lag1_median=("absolute_return_acf_lag1", "median"),
        absolute_return_acf_lag5_median=("absolute_return_acf_lag5", "median"),
        absolute_return_acf_lag21_median=("absolute_return_acf_lag21", "median"),
    ).reset_index()
    descriptive_summary.to_csv(data_dir / "descriptive_summary.csv", index=False, float_format="%.17g")

    decisions = pd.DataFrame(
        [
            ["Cakupan data", "Hanya split latih 2015-01-02 s.d. 2022-09-29", "Mencegah penggunaan validation/test pada konfigurasi analisis pendukung."],
            ["Harga", "Kolom Close Yahoo sesuai configs/data.yaml", "Konsisten dengan Close yang dipakai membentuk fitur dan target penelitian."],
            ["Missing", "Tidak diimputasi; semua Close positif berhingga yang teramati dipakai berurutan", "Menghindari penciptaan nilai sintetis; return yang melintasi gap dicatat."],
            ["Minimum observasi", str(MIN_OBSERVATIONS), "Keputusan desain untuk memastikan sekurang-kurangnya sekitar satu tahun sesi; bukan syarat baku ADF/KPSS."],
            ["ADF utama", "regression=c, autolag=AIC, maxlag=None", "Sesuai parameter yang diminta dan default statsmodels 0.14.6."],
            ["ADF sensitivitas", "regression=c, autolag=AIC, maxlag=12", "Membatasi kandidat lag maksimum menjadi 12; bukan fixed lag 12 dan bukan hasil utama."],
            ["KPSS", "regression=c, nlags=auto", "Uji stasioneritas level dengan lag data-dependent statsmodels."],
            ["Holm", "Per panel × jenis deret × jenis uji", "Menjaga keluarga hipotesis yang substantif dan tidak mencampur panel/transformasi/uji."],
        ],
        columns=["keputusan", "implementasi", "justifikasi"],
    )
    decisions.to_csv(data_dir / "methodological_decisions.csv", index=False)
    (reports_dir / "methodological_decisions.md").write_text(
        "# Keputusan Metodologis\n\n" + markdown_table(decisions) + "\n",
        encoding="utf-8",
    )

    observation_frame = pd.DataFrame(dataset_records)
    for panel in PANELS:
        sub = observation_frame[observation_frame["panel"] == panel]
        audit["panels"][panel]["valid_close_observations"] = {
            "min": int(sub["valid_close_observations"].min()),
            "median": float(sub["valid_close_observations"].median()),
            "max": int(sub["valid_close_observations"].max()),
        }
        audit["panels"][panel]["missing_panel_dates"] = {
            "min": int(sub["missing_panel_dates"].min()),
            "median": float(sub["missing_panel_dates"].median()),
            "max": int(sub["missing_panel_dates"].max()),
        }
        audit["panels"][panel]["gap_spanning_returns_total"] = int(sub["gap_spanning_returns"].sum())
    audit["library_versions"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "matplotlib": matplotlib.__version__,
    }
    (data_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    nominal_rows = summary[summary["keputusan"] == "Nominal"].drop(
        columns=["keputusan"]
    )
    holm_rows = summary[summary["keputusan"] == "Holm"][
        ["panel", "jenis_deret", "jenis_uji", "jumlah_penolakan"]
    ].rename(columns={"jumlah_penolakan": "jumlah_penolakan_holm"})
    table_main = nominal_rows.rename(
        columns={
            "jumlah_penolakan": "jumlah_penolakan_nominal_5pct",
            "persentase_penolakan": "persentase_penolakan_nominal_5pct",
            "jumlah_pvalue_terbatas": "jumlah_pvalue_terbatas_atau_tersensor",
        }
    ).merge(
        holm_rows,
        on=["panel", "jenis_deret", "jenis_uji"],
        how="left",
        validate="one_to_one",
    )
    table_main = table_main[
        [
            "panel",
            "jenis_deret",
            "jenis_uji",
            "jumlah_saham_diuji",
            "jumlah_penolakan_nominal_5pct",
            "persentase_penolakan_nominal_5pct",
            "jumlah_penolakan_holm",
            "jumlah_pvalue_terbatas_atau_tersensor",
            "status_keterbatasan_holm",
        ]
    ]
    table_main.to_csv(tables_dir / "table_stationarity_main.csv", index=False, float_format="%.17g")
    (tables_dir / "table_stationarity_main.md").write_text(
        "# Tabel Ringkasan Pengujian Stasioneritas\n\n" + markdown_table(table_main) + "\n",
        encoding="utf-8",
    )
    write_figures(per_stock, summary, joint, figures_dir)

    table_md = markdown_table(table_main)
    joint_lines = []
    for panel in PANELS:
        for series_type in ("log_price", "log_return"):
            sub = joint[(joint["panel"] == panel) & (joint["jenis_deret"] == series_type)]
            joint_lines.append(f"- {panel} {series_type}: " + "; ".join(f"{row.klasifikasi}={row.jumlah_saham}" for row in sub.itertuples()))
    sensitivity_lines = "\n".join(
        f"- {row.panel} {row.jenis_deret}: default={row.penolakan_adf_default}/100; maxlag 12={row.penolakan_adf_maxlag12}/100; keputusan berubah={row.keputusan_berubah}."
        for row in sensitivity.itertuples()
    )

    methodology = f"""# Metodologi Analisis Stasioneritas

Analisis menggunakan data asli panel ID-100 dan US-100 pada split latih 2 Januari 2015–29 September 2022. Seri berasal dari kolom `Close` Yahoo Finance yang tercatat pada konfigurasi penelitian sebagai `auto_adjust=false`, split-adjusted tanpa dividen. Pengujian dilakukan sebelum normalisasi penampang lintas dan z-score temporal. Log harga didefinisikan sebagai `ln(Close_t)`, sedangkan log-return harian adalah selisih log harga ketika kedua harga berada pada dua sesi berurutan dalam kalender panel. Nilai hilang tidak diimputasi; pasangan yang melintasi sesi hilang dikeluarkan dari deret return dan jumlahnya dicatat dalam audit.

Keterlacakan implementasi bersumber dari `configs/data.yaml`, manifest dan kalender pada `data/processed/ipo_before_2015/<panel>/`, CSV OHLCV pada `data/raw_with_warmup/<market>/`, pemuatan Yahoo pada `src/jepa_skripsi/data/yahoo.py`, serta pembentukan fitur pada `src/jepa_skripsi/data/features.py`. Hash sumber metadata dan setiap CSV saham disimpan dalam artefak audit.

ADF utama dijalankan dengan `maxlag=None`, `regression="c"`, dan `autolag="AIC"`. Pada statsmodels 0.14.6, `maxlag=None` memakai batas maksimum berbasis ukuran sampel, kemudian AIC memilih lag di antara kandidat. Sensitivitas memakai `maxlag=12` dengan AIC; artinya 12 adalah batas maksimum kandidat, bukan fixed lag. KPSS menggunakan `regression="c"` dan `nlags="auto"`. Taraf signifikansi nominal adalah 5%. ADF menguji H0 akar unit; KPSS menguji H0 stasioneritas level.

Koreksi Holm diterapkan secara terpisah untuk setiap kombinasi panel, jenis deret, dan jenis uji. P-value KPSS dari statsmodels diinterpolasi dari tabel dan dapat dilaporkan sebagai batas. Keputusan Holm berbasis angka tabel tetap disimpan, disertai status kepastian agar nilai yang tersensor tidak diperlakukan sebagai p-value eksak.

Aturan minimum 252 observasi merupakan keputusan desain penelitian untuk menjaga panjang deret sekurang-kurangnya sekitar satu tahun sesi perdagangan; aturan ini bukan syarat baku ADF atau KPSS. Seluruh keputusan dan jumlah saham terdampak dicatat dalam CSV audit.
"""
    (reports_dir / "methodology.md").write_text(methodology, encoding="utf-8")

    interpretation = f"""# Interpretasi Statistik

## Ringkasan nominal

{table_md}

## Klasifikasi gabungan ADF–KPSS

{chr(10).join(joint_lines)}

ADF dan KPSS memiliki hipotesis nol yang berlawanan. Kombinasi penolakan dipakai sebagai bukti yang saling melengkapi, bukan sebagai pembuktian seluruh sifat distribusi. Stasioneritas level tidak menjamin varians konstan, dan indikasi persistensi pada nilai absolut return tetap dapat muncul pada deret return yang konsisten dengan stasioneritas level. Pengujian return harian juga tidak menetapkan stasioneritas target cumulative log-return H1–H100.
"""
    (reports_dir / "statistical_interpretation.md").write_text(interpretation, encoding="utf-8")

    rm1 = f"""# Relevansi terhadap Rumusan Masalah 1

Rumusan resmi naskah: *Bagaimana perbandingan kinerja peramalan cumulative log-return saham Indonesia antara model yang menggunakan bobot hasil pre-training JEPA dengan metode Full Fine-Tuning dan model tanpa pre-training berdasarkan nilai MAE dan RMSE?*

**Direct empirical finding:** hasil ADF/KPSS pada tabel menunjukkan karakteristik log harga dan log-return harian pada split latih. Hasil ini mendukung alasan statistik untuk membahas return sebagai transformasi harga, tetapi tidak menguji akurasi JEPA.

**Descriptive contextual relationship:** hasil utama downstream yang tercatat menempatkan Zero-Return pada MAE 0,148256 dan RMSE 0,223721, sedangkan US100-FT dan Random memiliki galat yang sangat berdekatan pada sebagian perbandingan. Karakteristik return harian dapat dipakai sebagai konteks bahwa return berfluktuasi di sekitar level yang lebih stabil daripada log harga. Namun, ADF/KPSS tidak menguji distribusi target kumulatif H1–H100, fungsi loss, atau residual peramalan.

**Unsupported inference:** tidak dapat disimpulkan bahwa stasioneritas return menyebabkan Zero-Return unggul, bahwa hasil ADF/KPSS menyebabkan perbedaan MAE/RMSE, atau bahwa stasioneritas membuktikan manfaat pre-training. Klaim tersebut tidak dimasukkan ke draft Bab 6.
"""
    (reports_dir / "relevance_to_RM1.md").write_text(rm1, encoding="utf-8")

    rm2 = f"""# Relevansi terhadap Rumusan Masalah 2

Rumusan resmi naskah: *Bagaimana perbandingan kinerja peramalan cumulative log-return saham Indonesia antara model JEPA yang menjalani pre-training pada pasar saham Indonesia dan Amerika Serikat untuk masing-masing metode Frozen-Backbone Probing dan Full Fine-Tuning berdasarkan nilai MAE dan RMSE?*

**Direct empirical finding:** proporsi penolakan dan klasifikasi gabungan ID-100 serta US-100 tersedia pada tabel dan gambar. Perbandingan ini hanya menggambarkan karakteristik univariat log harga/log-return pada split latih masing-masing pasar.

**Descriptive contextual relationship:** hasil downstream mencatat galat US100-LP/FT lebih rendah daripada ID100-LP/FT pada target ID-100 dalam pengujian utama. Kemiripan atau perbedaan pola stasioneritas dapat dipakai sebagai konteks pasar sumber, tetapi tidak mengukur kualitas embedding JEPA dan tidak mengisolasi komposisi saham, kalender perdagangan, presisi pre-training, atau distribusi fitur lain.

**Unsupported inference:** kesamaan stasioneritas tidak membuktikan transfer berhasil, dan perbedaan stasioneritas tidak membuktikan negative transfer. Jika pola kedua panel serupa sementara performa transfer berbeda, hasil ini justru menunjukkan bahwa ADF/KPSS saja tidak cukup menjelaskan perbedaan performa.
"""
    (reports_dir / "relevance_to_RM2.md").write_text(rm2, encoding="utf-8")

    chapter = f"""# 6.1.x Analisis Stasioneritas

Analisis stasioneritas dilakukan sebagai pemeriksaan pendukung karakteristik dataset pada panel ID-100 dan US-100. Pengujian dibatasi pada periode latih 2 Januari 2015 sampai 29 September 2022 sehingga konfigurasi dan interpretasinya tidak menggunakan informasi validasi atau pengujian. Deret yang dianalisis adalah log harga penutupan dan log-return harian sebelum normalisasi penampang lintas maupun z-score temporal.

Augmented Dickey–Fuller (ADF) digunakan dengan konstanta, pemilihan lag berbasis AIC, dan batas lag maksimum bawaan statsmodels, sedangkan Kwiatkowski–Phillips–Schmidt–Shin (KPSS) digunakan untuk stasioneritas level dengan pemilihan lag otomatis. Pada taraf 5%, ADF menguji hipotesis nol keberadaan akar unit, sedangkan KPSS menguji hipotesis nol stasioneritas level. Karena 100 saham diuji pada setiap panel, jenis deret, dan uji, koreksi Holm dihitung sebagai analisis tambahan pada masing-masing kelompok tersebut.

{table_md}

Perbedaan hasil log harga dan log-return perlu dibaca bersama hipotesis nol kedua uji. Klasifikasi gabungan disajikan dalam `stationarity_joint_summary.csv`. Hasil yang konsisten dengan stasioneritas level pada return harian tidak berarti volatilitas konstan, karena autokorelasi nilai absolut return tetap dapat menunjukkan persistensi volatilitas. Selain itu, hasil return satu hari tidak otomatis berlaku pada target cumulative log-return H1–H100.

Perbandingan ID-100 dan US-100 menunjukkan konteks statistik univariat masing-masing panel sebagaimana tercermin pada proporsi penolakan dan klasifikasi gabungan. Temuan ini dapat mendukung deskripsi kemiripan atau perbedaan karakteristik temporal pasar sumber. Namun, pengujian tidak mengendalikan komposisi saham, kalender perdagangan, presisi pre-training, struktur korelasi lintas saham, maupun distribusi keseluruhan 28 fitur.

Oleh sebab itu, analisis stasioneritas diposisikan sebagai konteks bagi penggunaan return dan interpretasi transfer representasi, bukan sebagai penjelasan kausal terhadap hasil RM1 atau RM2. Analisis ini tidak membuktikan bahwa stasioneritas menyebabkan Zero-Return unggul, tidak mengukur kualitas embedding JEPA, dan tidak membuktikan bahwa kesamaan stasioneritas menjamin keberhasilan transfer lintas pasar.
"""
    (reports_dir / "chapter6_draft.md").write_text(chapter, encoding="utf-8")

    references = """# Referensi

- Dickey, D. A., & Fuller, W. A. (1979). Distribution of the Estimators for Autoregressive Time Series With a Unit Root. *Journal of the American Statistical Association, 74*(366), 427–431. https://doi.org/10.1080/01621459.1979.10482531
- Said, S. E., & Dickey, D. A. (1984). Testing for Unit Roots in Autoregressive-Moving Average Models of Unknown Order. *Biometrika, 71*(3), 599–607. https://doi.org/10.1093/biomet/71.3.599
- Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the Null Hypothesis of Stationarity Against the Alternative of a Unit Root. *Journal of Econometrics, 54*(1–3), 159–178. https://doi.org/10.1016/0304-4076(92)90104-Y
- Schwert, G. W. (1989). Tests for Unit Roots: A Monte Carlo Investigation. *Journal of Business & Economic Statistics, 7*(2), 147–159. https://doi.org/10.1080/07350015.1989.10509723
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.
- statsmodels 0.14.6 documentation: `adfuller`, `kpss`, and `multipletests`. https://www.statsmodels.org/v0.14.6/
"""
    (reports_dir / "references.md").write_text(references, encoding="utf-8")

    checks = []
    checks.append(("Jumlah ticker tiap panel = 100 dan unik", all(audit["panels"][p]["ticker_count"] == 100 and audit["panels"][p]["ticker_unique_count"] == 100 for p in PANELS)))
    checks.append(("Tidak ada ticker yang diuji ganda per jenis deret", not per_stock.duplicated(["panel", "ticker", "series_type"]).any()))
    checks.append(("Periode utama hanya split latih", all((per_stock["first_valid_date"] >= "2015-01-02") & (per_stock["last_valid_date"] <= "2022-09-29"))))
    checks.append(("P-value ADF valid", per_stock.loc[per_stock["adf_status"] == "ok", "adf_pvalue"].between(0, 1).all()))
    checks.append(("P-value KPSS tabel valid", per_stock.loc[per_stock["kpss_status"] == "ok", "kpss_pvalue"].between(0, 1).all()))
    checks.append(("Keputusan ADF p-value dan nilai kritis konsisten", (per_stock["adf_reject_nominal_5pct"] == per_stock["adf_critical_decision_5pct"]).all()))
    checks.append(("Keputusan KPSS p-value dan nilai kritis konsisten", (per_stock["kpss_reject_nominal_5pct"] == per_stock["kpss_critical_decision_5pct"]).all()))
    checks.append(("Warning/batas KPSS disimpan", per_stock["kpss_pvalue_status"].notna().all()))
    checks.append(("Sensitivitas ADF tersedia untuk semua deret", (per_stock["adf_maxlag12_status"] == "ok").all()))
    checks.append(("Semua uji utama berhasil", ((per_stock["adf_status"] == "ok") & (per_stock["kpss_status"] == "ok")).all()))
    expected_lengths = observation_frame[
        ["panel", "ticker", "valid_close_observations", "valid_daily_return_observations"]
    ]
    observed_lengths = per_stock.pivot(
        index=["panel", "ticker"], columns="series_type", values="n_input"
    ).reset_index()
    length_check = expected_lengths.merge(
        observed_lengths,
        on=["panel", "ticker"],
        how="outer",
        validate="one_to_one",
    )
    checks.append(
        (
            "Panjang log harga sesuai jumlah Close valid",
            length_check["valid_close_observations"].eq(length_check["log_price"]).all(),
        )
    )
    checks.append(
        (
            "Panjang log-return sesuai pasangan sesi panel berurutan",
            length_check["valid_daily_return_observations"].eq(
                length_check["log_return"]
            ).all(),
        )
    )
    validation_status = "PASS" if all(value for _, value in checks) and not excluded_rows else "WARNING"
    validation = "# Laporan Validasi\n\n" + f"**Status: {validation_status}**\n\n" + "\n".join(f"- {'PASS' if value else 'FAIL'} — {name}" for name, value in checks)
    validation += f"\n\nSaham dikecualikan: {len(excluded_rows)}. Lihat `data/excluded_stocks.csv`.\n"
    validation += "\nKoreksi Holm KPSS memakai p-value tabel yang dilaporkan statsmodels. Baris dengan p-value di luar rentang tabel memiliki status kepastian tersendiri di CSV; angka Holm tersebut tidak boleh diperlakukan sebagai hasil eksak tanpa membaca kolom itu.\n"
    (reports_dir / "validation_report.md").write_text(validation, encoding="utf-8")

    finished = datetime.now(timezone.utc)
    logs.extend(
        [
            f"Finished UTC: {finished.isoformat()}",
            f"Duration seconds: {(finished - started).total_seconds():.3f}",
            f"Per-stock rows: {len(per_stock)}",
            f"Excluded stocks: {len(excluded_rows)}",
            f"Validation status: {validation_status}",
        ]
    )
    (reports_dir / "execution_log.txt").write_text("\n".join(logs) + "\n", encoding="utf-8")

    (output / "requirements.txt").write_text(
        f"numpy=={np.__version__}\npandas=={pd.__version__}\nscipy=={scipy.__version__}\nstatsmodels=={statsmodels.__version__}\nmatplotlib=={matplotlib.__version__}\n",
        encoding="utf-8",
    )
    readme = f"""# Analisis Stasioneritas ID-100 dan US-100

Status validasi: **{validation_status}**.

Jalankan ulang dari root repository:

```powershell
py -3.13 outputs/stationarity_analysis/scripts/run_stationarity.py
```

Analisis hanya memakai data latih dan tidak menjalankan training JEPA. CSV menyimpan angka presisi penuh; tabel Markdown dan gambar adalah bentuk pelaporan. Gunakan `reports/chapter6_draft.md` sebagai draft terpisah untuk ditinjau sebelum perubahan DOCX.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    file_rows = []
    for path in sorted(output.rglob("*")):
        if (
            path.is_file()
            and path.name not in {"stationarity_analysis_final.zip", "file_manifest.csv"}
            and "__pycache__" not in path.parts
            and path.suffix != ".pyc"
        ):
            file_rows.append({"path": str(path.relative_to(output)).replace("\\", "/"), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    pd.DataFrame(file_rows).to_csv(output / "file_manifest.csv", index=False)

    zip_path = output / "stationarity_analysis_final.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(output.rglob("*")):
            if (
                path.is_file()
                and path != zip_path
                and "__pycache__" not in path.parts
                and path.suffix != ".pyc"
            ):
                archive.write(path, arcname=str(path.relative_to(output)).replace("\\", "/"))
    with zipfile.ZipFile(zip_path, "r") as archive:
        bad = archive.testzip()
        names = set(archive.namelist())
    required = {
        "data/dataset_audit.json",
        "data/stationarity_per_stock.csv",
        "data/stationarity_summary.csv",
        "data/stationarity_joint_summary.csv",
        "data/methodological_decisions.csv",
        "data/excluded_stocks.csv",
        "figures/stationarity_rejection_rates.png",
        "figures/stationarity_joint_classification.png",
        "figures/stationarity_statistic_distribution.png",
        "tables/table_stationarity_main.csv",
        "tables/table_stationarity_main.md",
        "reports/chapter6_draft.md",
        "reports/validation_report.md",
        "scripts/run_stationarity.py",
        "requirements.txt",
        "README.md",
    }
    missing = sorted(required - names)
    if bad or missing:
        raise RuntimeError(f"ZIP validation failed: bad={bad}, missing={missing}")
    print(f"Completed: {zip_path}", flush=True)
    print(f"Validation: {validation_status}; files in ZIP: {len(names)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
