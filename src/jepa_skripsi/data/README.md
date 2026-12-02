# Data modules

Reusable CPU data pipeline:

- `yahoo.py`: candidate ticker handling, `yfinance` downloads, and raw CSV IO.
- `universe.py`: train-only ADV ranking and fixed-universe exports.
- `features.py`: causal OHLCV calculations and `[T, N, 28]` panel building.
- `normalize.py`: daily cross-sectional median/MAD scaling and train-only
  temporal z-scoring.
- `zarr_io.py`: split manifest, Zarr v2-compatible tensors, and metadata.

The feature order is defined in `features.FEATURE_NAMES` and checked against
`configs/feature_spec.yaml` before dataset creation.
