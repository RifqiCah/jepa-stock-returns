"""Build a normalized Zarr dataset for one JEPA market universe."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from jepa_skripsi.data.features import FEATURE_NAMES, build_feature_panel
from jepa_skripsi.data.yahoo import read_ohlcv_csv
from jepa_skripsi.data.zarr_io import (
    prepare_processed_arrays,
    write_processed_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("us", "id"), required=True)
    parser.add_argument("--universe-size", type=int, required=True)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--feature-spec", default="configs/feature_spec.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(
        (PROJECT_ROOT / args.config).read_text(encoding="utf-8")
    )
    feature_spec = yaml.safe_load(
        (PROJECT_ROOT / args.feature_spec).read_text(encoding="utf-8")
    )
    if args.universe_size not in config["universe"]["selections"][args.market]:
        raise ValueError(
            f"Universe size {args.universe_size} is not configured for "
            f"{args.market.upper()}."
        )
    if config["source"]["auto_adjust"] or (
        config["source"]["price_basis"] != feature_spec["price_basis"]
    ):
        raise ValueError(
            "Data-source and feature price-basis settings are inconsistent."
        )
    configured_names = tuple(
        feature
        for group in feature_spec["features"].values()
        for feature in group
    )
    if configured_names != FEATURE_NAMES:
        raise ValueError(
            "Feature specification order/names do not match the implementation."
        )

    paths = config["paths"]
    universe_dir = PROJECT_ROOT / paths["metadata_dir"][args.market]
    universe_file = universe_dir / f"universe_{args.universe_size}.csv"
    if not universe_file.is_file():
        raise FileNotFoundError(
            f"Universe file not found: {universe_file}. Run select_universe.py first."
        )
    universe = pd.read_csv(universe_file, dtype={"ticker": "string"})
    tickers = universe["ticker"].dropna().astype(str).tolist()
    if len(tickers) != args.universe_size:
        raise ValueError(
            f"{universe_file} contains {len(tickers)} tickers; "
            f"expected {args.universe_size}."
        )
    raw_dir = PROJECT_ROOT / paths["raw_dir"][args.market]
    bars = {
        ticker: read_ohlcv_csv(raw_dir / f"{ticker}.csv") for ticker in tickers
    }
    panel = build_feature_panel(
        bars,
        tickers,
        epsilon=float(feature_spec["normalization"]["epsilon"]),
    )
    values, asset_valid, close_prices, dates, metadata = prepare_processed_arrays(
        panel,
        config["splits"],
        epsilon=float(feature_spec["normalization"]["epsilon"]),
        mad_scale_factor=float(
            feature_spec["normalization"]["mad_scale_factor"]
        ),
        mad_zero_fallback=float(
            feature_spec["normalization"]["mad_zero_fallback"]
        ),
    )

    dataset_key = f"{args.market}_{args.universe_size}"
    output_dir = PROJECT_ROOT / paths["processed_dir"][dataset_key]
    zarr_path = write_processed_dataset(
        output_dir,
        values,
        asset_valid,
        close_prices,
        dates,
        tickers,
        FEATURE_NAMES,
        metadata,
    )
    print(
        f"Prepared {dataset_key}: X={values.shape}, "
        f"valid_assets={int(asset_valid.sum())}, Zarr={zarr_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
