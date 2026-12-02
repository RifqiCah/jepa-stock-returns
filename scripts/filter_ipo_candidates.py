"""Keep only current stock candidates whose first trading date predates train."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from jepa_skripsi.data.ipo import split_candidates_by_ipo_date
from jepa_skripsi.data.universe_sources import (
    fetch_idx_candidate_tickers,
    fetch_yahoo_first_trade_date,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
US_LOOKUP_WORKERS = 4
CACHE_WRITE_INTERVAL = 25


def _lookup_yahoo_date(ticker: str) -> dict[str, Any]:
    try:
        ipo_date = fetch_yahoo_first_trade_date(ticker)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if "quote not found for symbol" in message.lower():
            return {
                "ticker": ticker,
                "ipo_date": None,
                "lookup_status": "missing_date",
                "lookup_error": message,
                "metadata_source": "Yahoo Finance chart meta.firstTradeDate",
            }
        return {
            "ticker": ticker,
            "ipo_date": None,
            "lookup_status": "lookup_error",
            "lookup_error": message,
            "metadata_source": "Yahoo Finance chart meta.firstTradeDate",
        }
    return {
        "ticker": ticker,
        "ipo_date": ipo_date,
        "lookup_status": "ok" if ipo_date else "missing_date",
        "lookup_error": None,
        "metadata_source": "Yahoo Finance chart meta.firstTradeDate",
    }


def _write_cache(cache: pd.DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache.drop_duplicates("ticker", keep="last").sort_values("ticker").to_csv(
        cache_path, index=False
    )


def _fetch_us_dates(
    tickers: list[str], cache_path: Path, refresh: bool
) -> pd.DataFrame:
    columns = [
        "ticker",
        "ipo_date",
        "lookup_status",
        "lookup_error",
        "metadata_source",
    ]
    if cache_path.is_file() and not refresh:
        cache = pd.read_csv(cache_path, dtype={"ticker": "string"})
        if "metadata_source" not in cache:
            cache["metadata_source"] = cache["lookup_status"].map(
                lambda status: (
                    "Yahoo Finance first-trade date metadata"
                    if status == "ok"
                    else "legacy quote metadata"
                )
            )
        cache = cache.reindex(columns=columns)
    else:
        cache = pd.DataFrame(columns=columns)

    cached_success = cache.loc[
        cache["lookup_status"].eq("ok")
        | (
            cache["lookup_status"].eq("missing_date")
            & cache["metadata_source"].isin(
                [
                    "Yahoo Finance first-trade date",
                    "Yahoo Finance chart meta.firstTradeDate",
                ]
            )
        ),
        "ticker",
    ].dropna()
    pending = sorted(set(tickers) - set(cached_success.astype(str)))
    rows_by_ticker = {
        str(row["ticker"]): row
        for row in cache.to_dict(orient="records")
        if pd.notna(row.get("ticker"))
    }
    if pending:
        with ThreadPoolExecutor(max_workers=US_LOOKUP_WORKERS) as executor:
            futures = {
                executor.submit(_lookup_yahoo_date, ticker): ticker
                for ticker in pending
            }
            completed = 0
            for future in as_completed(futures):
                result = future.result()
                rows_by_ticker[result["ticker"]] = result
                completed += 1
                if completed % CACHE_WRITE_INTERVAL == 0:
                    _write_cache(pd.DataFrame(rows_by_ticker.values()), cache_path)
                    print(
                        f"Yahoo IPO metadata: {completed}/{len(pending)} "
                        f"new tickers checked."
                    )

    updated = pd.DataFrame(rows_by_ticker.values(), columns=columns)
    _write_cache(updated, cache_path)
    return updated.loc[updated["ticker"].isin(tickers)].reset_index(drop=True)


def _load_candidates(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Candidate file not found: {path}. "
            "Run build_candidate_tickers.py first."
        )
    candidates = pd.read_csv(
        path, dtype={"ticker": "string"}, keep_default_na=False
    )
    if "ticker" not in candidates:
        raise ValueError(f"Candidate file has no ticker column: {path}")
    candidates = candidates.dropna(subset=["ticker"]).copy()
    candidates["ticker"] = candidates["ticker"].str.strip()
    candidates = candidates.loc[candidates["ticker"].ne("")].copy()
    if candidates["ticker"].duplicated().any():
        raise ValueError(f"Candidate file contains duplicate tickers: {path}")
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("us", "id"), required=True)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(
        (PROJECT_ROOT / args.config).read_text(encoding="utf-8")
    )
    market = args.market
    metadata_dir = PROJECT_ROOT / config["paths"]["metadata_dir"][market]
    candidates = _load_candidates(
        PROJECT_ROOT / config["paths"]["candidate_tickers"][market]
    )

    if market == "id":
        profiles = fetch_idx_candidate_tickers()
        dates = profiles[["ticker", "ipo_date"]].rename(
            columns={"ipo_date": "ipo_date"}
        )
        candidates = candidates.drop(columns=["ipo_date"], errors="ignore").merge(
            dates, on="ticker", how="left", validate="one_to_one"
        )
        candidates["ipo_date_source"] = "IDX TanggalPencatatan"
        candidates["lookup_status"] = candidates["ipo_date"].map(
            lambda value: "ok" if pd.notna(value) else "missing_date"
        )
        candidates["lookup_error"] = None
    else:
        cache_path = metadata_dir / "ipo_date_cache.csv"
        date_cache = _fetch_us_dates(
            candidates["ticker"].tolist(), cache_path, args.refresh
        )
        candidates = candidates.drop(columns=["ipo_date"], errors="ignore").merge(
            date_cache, on="ticker", how="left", validate="one_to_one"
        )
        candidates["ipo_date_source"] = "Yahoo Finance first-trade date metadata"

    candidates["lookup_status"] = candidates["lookup_status"].fillna(
        "lookup_error"
    )
    missing_date = candidates["lookup_status"].eq("missing_date")
    candidates.loc[missing_date, "lookup_error"] = (
        "No IPO date metadata returned."
    )
    eligible, excluded = split_candidates_by_ipo_date(
        candidates, config["universe"]["ipo_cutoff"]
    )

    eligibility_path = metadata_dir / "ipo_eligibility.csv"
    candidates = candidates.merge(
        pd.concat([eligible, excluded])[["ticker", "eligibility_status"]],
        on="ticker",
        how="left",
        validate="one_to_one",
    )
    metadata_dir.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(eligibility_path, index=False)
    unresolved = candidates.loc[
        candidates["lookup_status"].isin(["lookup_error", "missing_date"])
    ]
    unresolved.to_csv(metadata_dir / "ipo_date_unresolved.csv", index=False)

    lookup_errors = candidates["lookup_status"].eq("lookup_error")
    if lookup_errors.any():
        raise RuntimeError(
            f"{int(lookup_errors.sum())} IPO-date lookups failed. "
            f"Review {eligibility_path} and rerun after resolving the errors; "
            "no eligible-ticker file was written."
        )

    eligible_path = PROJECT_ROOT / config["paths"]["eligible_tickers"][market]
    eligible_path.parent.mkdir(parents=True, exist_ok=True)
    eligible.loc[:, ["ticker"]].to_csv(eligible_path, index=False)
    print(
        f"{market.upper()}: {len(eligible)} eligible before "
        f"{config['universe']['ipo_cutoff']}; "
        f"{len(excluded)} excluded or unresolved. "
        f"Audit: {eligibility_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
