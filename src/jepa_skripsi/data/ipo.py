"""Eligibility rules for stocks with a verified listing date."""

from __future__ import annotations

from typing import Tuple

import pandas as pd


def split_candidates_by_ipo_date(
    candidates: pd.DataFrame, train_start: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split candidates listed strictly before train_start from all others."""
    required = {"ticker", "ipo_date"}
    if not required.issubset(candidates.columns):
        raise ValueError(f"IPO candidates are missing columns: {sorted(required-set(candidates.columns))}")
    if candidates["ticker"].duplicated().any():
        raise ValueError("IPO candidate tickers must be unique.")

    cutoff = pd.Timestamp(train_start).normalize()
    dates = pd.to_datetime(candidates["ipo_date"], errors="coerce", utc=True)
    dates = dates.dt.tz_convert(None).dt.normalize()
    result = candidates.copy()
    result["ipo_date"] = dates.dt.strftime("%Y-%m-%d")
    result["eligibility_status"] = "ipo_date_unknown"
    result.loc[dates >= cutoff, "eligibility_status"] = "ipo_on_or_after_train_start"
    result.loc[dates < cutoff, "eligibility_status"] = "eligible_pre_train"
    eligible = result.loc[result["eligibility_status"] == "eligible_pre_train"].copy()
    excluded = result.loc[result["eligibility_status"] != "eligible_pre_train"].copy()
    return eligible.reset_index(drop=True), excluded.reset_index(drop=True)
