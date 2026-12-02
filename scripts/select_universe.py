"""Rank candidate stocks using training-period average dollar volume."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from jepa_skripsi.data.universe import (
    rank_by_average_dollar_volume,
    save_universe_selections,
)
from jepa_skripsi.data.yahoo import read_candidate_tickers, read_ohlcv_csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("us", "id"), required=True)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--tickers-file")
    args = parser.parse_args()

    config = yaml.safe_load(
        (PROJECT_ROOT / args.config).read_text(encoding="utf-8")
    )
    market = args.market
    paths = config["paths"]
    ticker_file = PROJECT_ROOT / (
        args.tickers_file or paths["eligible_tickers"][market]
    )
    if not ticker_file.is_file():
        raise FileNotFoundError(
            f"IPO-eligible ticker file not found: {ticker_file}. "
            "Run filter_ipo_candidates.py first."
        )
    tickers = read_candidate_tickers(
        ticker_file, market, config["universe"]["id_suffix"]
    )
    raw_dir = PROJECT_ROOT / paths["raw_adv_dir"][market]
    available = [
        ticker for ticker in tickers if (raw_dir / f"{ticker}.csv").is_file()
    ]
    missing = sorted(set(tickers) - set(available))
    if not available:
        raise FileNotFoundError(
            f"No ADV-period OHLCV files found in {raw_dir}. "
            "Run download_ohlcv.py --stage adv first."
        )
    rankings = []
    no_adv = []
    for ticker in available:
        ticker_ranking = rank_by_average_dollar_volume(
            {ticker: read_ohlcv_csv(raw_dir / f"{ticker}.csv")},
            config["universe"]["adv_start"],
            config["universe"]["adv_end"],
        )
        if not ticker_ranking.empty:
            rankings.append(ticker_ranking)
        else:
            no_adv.append(ticker)
    if not rankings:
        raise ValueError("No candidates have valid ADV observations in train.")
    missing = sorted(set(missing) | set(no_adv))
    if missing:
        missing_path = (
            PROJECT_ROOT / paths["metadata_dir"][market] / "missing_adv_data.csv"
        )
        missing_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"ticker": missing}).to_csv(missing_path, index=False)
        print(
            f"Excluding {len(missing)} candidates without valid ADV-period data; "
            f"see {missing_path}."
        )
    ranking = (
        pd.concat(rankings, ignore_index=True)
        .sort_values(["adv", "ticker"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    sizes = config["universe"]["selections"][market]
    metadata_dir = PROJECT_ROOT / paths["metadata_dir"][market]
    save_universe_selections(ranking, metadata_dir, sizes)
    print(
        f"Saved ADV ranking ({len(ranking)} candidates) and "
        f"top-{', '.join(map(str, sizes))} universes to {metadata_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
