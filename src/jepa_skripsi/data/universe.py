"""Fixed-universe selection using training-period average dollar volume."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd


def rank_by_average_dollar_volume(
    bars_by_ticker: Mapping[str, pd.DataFrame],
    train_start: str,
    train_end: str,
) -> pd.DataFrame:
    """Rank tickers by mean Close * Volume over valid training observations."""
    start = pd.Timestamp(train_start)
    end = pd.Timestamp(train_end)
    if end < start:
        raise ValueError("train_end must be on or after train_start.")

    rows: list[dict[str, object]] = []
    for ticker, frame in bars_by_ticker.items():
        if not {"Close", "Volume"}.issubset(frame.columns):
            raise ValueError(f"{ticker} is missing Close or Volume.")
        dates = pd.DatetimeIndex(pd.to_datetime(frame.index))
        if dates.tz is not None:
            dates = dates.tz_localize(None)
        dates = dates.normalize()
        in_train = (dates >= start) & (dates <= end)
        close = pd.to_numeric(frame["Close"], errors="coerce").to_numpy()
        volume = pd.to_numeric(frame["Volume"], errors="coerce").to_numpy()
        valid = in_train & pd.notna(close) & pd.notna(volume)
        valid &= (close > 0) & (volume >= 0)
        dollar_volume = close[valid] * volume[valid]
        if dollar_volume.size == 0:
            adv = float("nan")
        else:
            adv = float(dollar_volume.mean())
        rows.append(
            {
                "ticker": ticker,
                "adv": adv,
                "valid_days": int(dollar_volume.size),
            }
        )

    ranking = pd.DataFrame(rows)
    ranking = ranking.dropna(subset=["adv"])
    return ranking.sort_values(
        ["adv", "ticker"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)


def save_universe_selections(
    ranking: pd.DataFrame, output_dir: str | Path, sizes: list[int]
) -> None:
    """Write the complete ranking and top-N ticker lists."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output_dir / "adv_ranking.csv", index=False)
    for size in sizes:
        if size <= 0:
            raise ValueError(f"Universe size must be positive: {size}")
        if len(ranking) < size:
            raise ValueError(
                f"Requested top {size} tickers, but only {len(ranking)} "
                "have valid ADV data."
            )
        ranking.head(size)[["ticker"]].to_csv(
            output_dir / f"universe_{size}.csv", index=False
        )
