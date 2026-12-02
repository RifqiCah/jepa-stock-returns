"""Market data preparation and dataset contracts."""

from .features import FEATURE_NAMES, FeaturePanel, build_feature_panel
from .normalize import normalize_feature_tensor
from .universe import rank_by_average_dollar_volume, save_universe_selections
from .yahoo import download_market_data, read_candidate_tickers, read_ohlcv_csv
from .zarr_io import prepare_processed_arrays, write_processed_dataset

__all__ = [
    "FEATURE_NAMES",
    "FeaturePanel",
    "build_feature_panel",
    "download_market_data",
    "normalize_feature_tensor",
    "prepare_processed_arrays",
    "rank_by_average_dollar_volume",
    "read_candidate_tickers",
    "read_ohlcv_csv",
    "save_universe_selections",
    "write_processed_dataset",
]
