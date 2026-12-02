"""Download candidate OHLCV bars from Yahoo Finance."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from jepa_skripsi.data.yahoo import download_market_data, read_candidate_tickers

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("us", "id"), required=True)
    parser.add_argument("--stage", choices=("adv", "selected"), default="adv")
    parser.add_argument("--universe-size", type=int)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = config["source"]
    paths = config["paths"]
    if args.stage == "adv":
        if args.universe_size is not None:
            parser.error("--universe-size is only valid with --stage selected.")
        ticker_path = PROJECT_ROOT / paths["eligible_tickers"][args.market]
        if not ticker_path.is_file():
            raise FileNotFoundError(
                f"IPO-eligible ticker file not found: {ticker_path}. "
                "Run filter_ipo_candidates.py before downloading ADV data."
            )
        tickers = read_candidate_tickers(
            ticker_path, args.market, config["universe"]["id_suffix"]
        )
        start_date = config["universe"]["adv_start"]
        end_date = config["universe"]["adv_end"]
        output_dir = PROJECT_ROOT / paths["raw_adv_dir"][args.market]
    else:
        sizes = config["universe"]["selections"][args.market]
        universe_size = args.universe_size or max(sizes)
        if universe_size not in sizes:
            parser.error(
                f"--universe-size must be one of {sizes} for {args.market.upper()}."
            )
        universe_path = (
            PROJECT_ROOT
            / paths["metadata_dir"][args.market]
            / f"universe_{universe_size}.csv"
        )
        if not universe_path.is_file():
            raise FileNotFoundError(
                f"Universe file not found: {universe_path}. "
                "Run select_universe.py first."
            )
        tickers = (
            pd.read_csv(universe_path, dtype={"ticker": "string"})["ticker"]
            .dropna()
            .astype(str)
            .tolist()
        )
        start_date = source["feature_history_start_date"]
        if pd.Timestamp(start_date) >= pd.Timestamp(source["start_date"]):
            raise ValueError(
                "feature_history_start_date must be earlier than the model start_date."
            )
        end_date = source["end_date_inclusive"]
        output_dir = PROJECT_ROOT / paths["raw_dir"][args.market]

    status = download_market_data(
        tickers,
        start_date,
        end_date,
        output_dir,
        auto_adjust=source["auto_adjust"],
        actions=source["actions"],
        force=args.force,
    )

    counts = status["status"].value_counts().to_dict()
    print(f"Download status for {args.market.upper()}: {counts}")
    failures = status[status["status"] == "no_data"]
    if not failures.empty:
        print(
            f"No OHLCV returned for {len(failures)} tickers; "
            f"see {output_dir / 'download_status.csv'}."
        )
        if args.stage == "selected":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
