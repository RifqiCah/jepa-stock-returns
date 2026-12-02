"""Build candidate ticker files from current exchange listings."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from jepa_skripsi.data.universe_sources import fetch_candidate_tickers

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("us", "id"), required=True)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--output")
    args = parser.parse_args()

    config = yaml.safe_load(
        (PROJECT_ROOT / args.config).read_text(encoding="utf-8")
    )
    output_path = PROJECT_ROOT / (
        args.output or config["paths"]["candidate_tickers"][args.market]
    )
    candidates = fetch_candidate_tickers(args.market)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(output_path, index=False)
    print(
        f"Saved {len(candidates)} current {args.market.upper()} "
        f"candidate stocks to {output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
