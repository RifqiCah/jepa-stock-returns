from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import zarr

from scripts.filter_ipo_candidates import _load_candidates
from jepa_skripsi.data.features import (
    FEATURE_NAMES,
    FeaturePanel,
    build_feature_panel,
)
from jepa_skripsi.data.ipo import split_candidates_by_ipo_date
from jepa_skripsi.data.normalize import normalize_feature_tensor
from jepa_skripsi.data.universe import rank_by_average_dollar_volume
from jepa_skripsi.data.universe_sources import (
    fetch_yahoo_first_trade_date,
    parse_idx_company_profiles,
    parse_us_symbol_directories,
)
from jepa_skripsi.data.yahoo import (
    download_market_data,
    normalize_ticker,
    normalize_yahoo_frame,
    read_candidate_tickers,
    read_ohlcv_csv,
)
from jepa_skripsi.data.zarr_io import (
    prepare_processed_arrays,
    write_processed_dataset,
)
from jepa_skripsi.downstream.windows import (
    ForecastWindowDataset,
    load_forecast_window_dataset,
)


def _bars(dates: pd.DatetimeIndex, offset: float = 0.0) -> pd.DataFrame:
    steps = np.arange(len(dates), dtype=np.float64)
    returns = 0.001 + 0.0005 * np.sin(steps / 3.0 + offset)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_price = close * np.exp(0.0003 * np.cos(steps / 5.0 + offset))
    high = np.maximum(open_price, close) * 1.01
    low = np.minimum(open_price, close) * 0.99
    volume = 1000.0 + (steps % 17) * 20.0
    return pd.DataFrame(
        {
            "Open": open_price,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )


def test_feature_panel_matches_feature_contract_and_masks_warmup() -> None:
    dates = pd.bdate_range("2015-01-02", periods=150)
    bars = {"AAA": _bars(dates), "BBB": _bars(dates, offset=0.4)}

    panel = build_feature_panel(bars, ["AAA", "BBB"])

    assert panel.values.shape == (150, 2, 28)
    assert panel.feature_names == FEATURE_NAMES
    assert not panel.asset_valid[:126].any()
    assert panel.asset_valid[126:].all()
    expected = np.log(bars["AAA"]["Close"].iloc[126] / bars["AAA"]["Close"].iloc[125])
    assert panel.values[126, 0, FEATURE_NAMES.index("log_ret_1")] == pytest.approx(
        expected
    )


def test_missing_session_invalidates_feature_window_without_forward_fill() -> None:
    dates = pd.bdate_range("2015-01-02", periods=150)
    complete = _bars(dates)
    incomplete = complete.drop(dates[130])

    panel = build_feature_panel(
        {"AAA": complete, "BBB": incomplete}, ["AAA", "BBB"]
    )

    assert panel.asset_valid[131, 1] == np.False_
    assert np.isnan(panel.values[131, 1]).all()


def test_adv_uses_only_training_dates() -> None:
    dates = pd.to_datetime(["2015-01-02", "2015-01-05", "2024-01-02"])
    bars_a = pd.DataFrame(
        {"Close": [10.0, 10.0, 1_000_000.0], "Volume": [10.0, 10.0, 1_000_000.0]},
        index=dates,
    )
    bars_b = pd.DataFrame(
        {"Close": [20.0, 20.0, 1.0], "Volume": [10.0, 10.0, 1.0]},
        index=dates,
    )

    ranking = rank_by_average_dollar_volume(
        {"AAA": bars_a, "BBB": bars_b}, "2015-01-02", "2022-09-29"
    )

    assert ranking["ticker"].tolist() == ["BBB", "AAA"]
    assert ranking["adv"].tolist() == [200.0, 100.0]
    assert ranking["valid_days"].tolist() == [2, 2]


def test_temporal_normalization_is_fit_only_on_training_dates() -> None:
    dates = pd.date_range("2020-01-01", periods=3, freq="D")
    values = np.array(
        [
            [[1.0, 10.0], [3.0, 30.0]],
            [[2.0, 20.0], [4.0, 40.0]],
            [[5.0, 50.0], [7.0, 70.0]],
        ]
    )
    changed_validation = values.copy()
    changed_validation[2] *= 10000

    normalized_a, stats_a = normalize_feature_tensor(
        values, dates, "2020-01-01", "2020-01-02"
    )
    normalized_b, stats_b = normalize_feature_tensor(
        changed_validation, dates, "2020-01-01", "2020-01-02"
    )

    assert stats_a["temporal_mean"] == stats_b["temporal_mean"]
    assert stats_a["temporal_std"] == stats_b["temporal_std"]
    np.testing.assert_allclose(normalized_a[:2], normalized_b[:2])


def test_yahoo_download_uses_split_adjusted_close_and_inclusive_end(
    tmp_path,
) -> None:
    dates = pd.date_range("2020-01-02", periods=2)
    response = _bars(dates)
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return response

    status = download_market_data(
        ["AAA"],
        "2020-01-02",
        "2020-01-03",
        tmp_path,
        download_function=fake_download,
    )

    assert calls[0]["auto_adjust"] is False
    assert calls[0]["actions"] is True
    assert calls[0]["end"] == "2020-01-04"
    assert status.loc[0, "status"] == "downloaded"
    stored = read_ohlcv_csv(tmp_path / "AAA.csv")
    assert "Close" in stored


def test_yahoo_batch_download_splits_multiindex_per_ticker(tmp_path) -> None:
    dates = pd.date_range("2020-01-02", periods=2)
    columns = pd.MultiIndex.from_product(
        [["AAA", "BBB"], ["Open", "High", "Low", "Close", "Volume"]]
    )
    values = np.tile(
        np.array([10.0, 11.0, 9.0, 10.5, 100.0]), (len(dates), 2)
    )
    response = pd.DataFrame(
        values,
        index=dates,
        columns=columns,
    )
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return response

    status = download_market_data(
        ["AAA", "BBB"],
        "2020-01-02",
        "2020-01-03",
        tmp_path,
        download_function=fake_download,
    )

    assert calls[0]["tickers"] == ["AAA", "BBB"]
    assert set(status["status"]) == {"downloaded"}
    assert read_ohlcv_csv(tmp_path / "AAA.csv").shape[0] == 2
    assert read_ohlcv_csv(tmp_path / "BBB.csv").shape[0] == 2


def test_yahoo_batch_marks_all_missing_quotes_as_no_data(tmp_path) -> None:
    dates = pd.date_range("2020-01-02", periods=2)
    columns = pd.MultiIndex.from_product(
        [["AAA"], ["Open", "High", "Low", "Close", "Volume"]]
    )
    response = pd.DataFrame(np.nan, index=dates, columns=columns)

    status = download_market_data(
        ["AAA"],
        "2020-01-02",
        "2020-01-03",
        tmp_path,
        download_function=lambda **kwargs: response,
    )

    assert status.loc[0, "status"] == "no_data"
    assert not (tmp_path / "AAA.csv").exists()


def test_yahoo_download_rejects_dividend_adjusted_prices(tmp_path) -> None:
    with pytest.raises(ValueError, match="auto_adjust must be False"):
        download_market_data(
            ["AAA"],
            "2020-01-02",
            "2020-01-03",
            tmp_path,
            auto_adjust=True,
            download_function=lambda **kwargs: pd.DataFrame(),
        )


def test_yahoo_multiindex_columns_and_idx_suffix(tmp_path) -> None:
    dates = pd.date_range("2020-01-02", periods=2)
    source = _bars(dates)
    source.columns = pd.MultiIndex.from_product(
        [["AAA"], source.columns], names=["Ticker", "Price"]
    )

    normalized = normalize_yahoo_frame(source)
    candidate_file = tmp_path / "tickers.csv"
    pd.DataFrame({"ticker": ["bbca"]}).to_csv(candidate_file, index=False)

    assert list(normalized.columns) == [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]
    assert read_candidate_tickers(candidate_file, "id") == ["BBCA.JK"]
    assert normalize_ticker("BBCA.JK", "id") == "BBCA.JK"


def test_candidate_reader_preserves_ticker_named_na(tmp_path) -> None:
    candidate_file = tmp_path / "candidates.csv"
    candidate_file.write_text("ticker\nNA\n\n", encoding="utf-8")

    assert read_candidate_tickers(candidate_file, "us") == ["NA"]


def test_ipo_candidate_loader_preserves_ticker_named_na(tmp_path) -> None:
    candidate_file = tmp_path / "candidates.csv"
    candidate_file.write_text(
        "ticker,security_name\nNA,Example Corporation Common Stock\n",
        encoding="utf-8",
    )

    candidates = _load_candidates(candidate_file)

    assert candidates["ticker"].tolist() == ["NA"]


def test_current_exchange_directory_filters_non_common_securities() -> None:
    nasdaq = "\n".join(
        [
            "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares",
            "AAA|AAA Corporation - Common Stock|G|N|N|100|N|N",
            "|Missing Symbol Common Stock|G|N|N|100|N|N",
            "ETF1|Example Equity ETF|G|N|N|100|Y|N",
            "WARR|Example Corporation - Warrant|G|N|N|100|N|N",
            "WARRS|Example Corporation Warrants|G|N|N|100|N|N",
            "PFD|Example Corporation Dep Shs Pfd Series A|G|N|N|100|N|N",
            "PREF|Example Corporation Preference Shares|G|N|N|100|N|N",
            "PREF2|Example Corporation 6.95% Series F|G|N|N|100|N|N",
            "TRUST|Example Trust VI|G|N|N|100|N|N",
            "TEST|Test Corporation - Common Stock|G|Y|N|100|N|N",
            "File Creation Time: 120220261200",
        ]
    )
    other = "\n".join(
        [
            "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol",
            "BBB|BBB Corporation Common Stock|N|BBB|N|100|N|BBB",
            "CCC.A|CCC Corporation Class A Common Stock|A|CCC.A|N|100|N|CCC.A",
            "FUND|Example Fund|N|FUND|Y|100|N|FUND",
            "PST|Example Public Shares|P|PST|N|100|N|PST",
        ]
    )

    candidates = parse_us_symbol_directories(nasdaq, other)

    assert candidates["ticker"].tolist() == ["AAA", "BBB", "CCC-A"]
    assert candidates["exchange"].tolist() == [
        "NASDAQ",
        "NYSE",
        "NYSE American",
    ]


def test_idx_candidate_profiles_are_normalized() -> None:
    candidates = parse_idx_company_profiles(
        {
            "data": [
                {
                    "KodeEmiten": " bbca ",
                    "NamaEmiten": "Bank Central Asia",
                    "TanggalPencatatan": "2000-05-30T00:00:00",
                },
                {
                    "KodeEmiten": "BBRI",
                    "NamaEmiten": "Bank Rakyat Indonesia",
                    "TanggalPencatatan": "2003-11-10T00:00:00",
                },
                {
                    "KodeEmiten": "BOND",
                    "NamaEmiten": "Bond-only issuer",
                    "EfekEmiten_Saham": False,
                },
            ]
        }
    )

    assert candidates["ticker"].tolist() == ["BBCA.JK", "BBRI.JK"]
    assert candidates["ipo_date"].tolist() == ["2000-05-30", "2003-11-10"]


def test_ipo_eligibility_requires_listing_before_train_start() -> None:
    candidates = pd.DataFrame(
        {
            "ticker": ["OLD", "ON_START", "NEW", "UNKNOWN"],
            "ipo_date": ["2014-12-31", "2015-01-02", "2022-01-28", None],
        }
    )

    eligible, excluded = split_candidates_by_ipo_date(
        candidates, "2015-01-02"
    )

    assert eligible["ticker"].tolist() == ["OLD"]
    assert excluded["ticker"].tolist() == ["ON_START", "NEW", "UNKNOWN"]
    assert excluded["eligibility_status"].tolist() == [
        "ipo_on_or_after_train_start",
        "ipo_on_or_after_train_start",
        "ipo_date_unknown",
    ]


def test_yahoo_first_trade_date_metadata_is_normalized() -> None:
    payload = {
        "chart": {
            "result": [
                {"meta": {"firstTradeDate": 1643335200}},
            ],
            "error": None,
        }
    }
    date = fetch_yahoo_first_trade_date(
        "BAUT.JK",
        chart_fetcher=lambda ticker: payload,
    )

    assert date == "2022-01-28"


def test_zarr_export_matches_upstream_manifest_contract(tmp_path) -> None:
    dates = pd.date_range("2019-12-30", periods=5)
    raw = np.array(
        [
            [[1.0, 11.0], [3.0, 33.0]],
            [[2.0, 12.0], [4.0, 34.0]],
            [[5.0, 15.0], [7.0, 37.0]],
            [[8.0, 18.0], [10.0, 40.0]],
            [[11.0, 21.0], [13.0, 43.0]],
        ]
    )
    panel = FeaturePanel(
        dates=dates,
        tickers=("AAA", "BBB"),
        feature_names=("f1", "f2"),
        values=raw,
        asset_valid=np.ones((len(dates), 2), dtype=bool),
        close_prices=raw[:, :, 0],
    )
    split_config = {
        "train": {"start": "2020-01-01", "end": "2020-01-01"},
        "validation": {"start": "2020-01-02", "end": "2020-01-02"},
        "test": {"start": "2020-01-03", "end": "2020-01-03"},
    }

    values, valid, closes, output_dates, metadata = prepare_processed_arrays(
        panel, split_config
    )
    zarr_path = write_processed_dataset(
        tmp_path,
        values,
        valid,
        closes,
        output_dates,
        panel.tickers,
        panel.feature_names,
        metadata,
    )
    group = zarr.open_group(str(zarr_path), mode="r")
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))

    assert group["X"].shape == (3, 2, 2)
    assert group["asset_valid"].shape == (3, 2)
    assert group["Close"].shape == (3, 2)
    assert output_dates[0] == pd.Timestamp("2020-01-01")
    assert set(manifest["splits"]) == {"train", "val", "test"}
    assert manifest["splits"]["val"]["end_idx"] == 2
    assert manifest["splits"]["test"]["start_idx"] == 2


def test_downstream_windows_keep_context_and_targets_inside_split() -> None:
    dates = pd.date_range("2020-01-01", periods=20)
    features = np.arange(20 * 2 * 1, dtype=np.float32).reshape(20, 2, 1)
    closes = np.tile(np.arange(100.0, 120.0)[:, None], (1, 2))
    closes[9, 0] = np.nan
    valid = np.ones((20, 2), dtype=bool)
    dataset = ForecastWindowDataset(
        features,
        closes,
        valid,
        dates,
        {"start_idx": 5, "end_idx": 15},
        "val",
        context_length=3,
        max_horizon=2,
    )

    sample = dataset[0]

    assert sample["features"].shape == (3, 2, 1)
    assert sample["asset_mask"].shape == (3, 2)
    assert sample["targets"].shape == (2, 2)
    assert sample["origin_date"] == "2020-01-08"
    expected = np.log(closes[9, 1] / closes[7, 1])
    assert sample["targets"][1, 1] == pytest.approx(expected)
    assert not sample["target_mask"][0, 1]
    assert sample["targets"][0, 1] == 0
    assert dataset.origins[-1] + 2 < 15


def test_downstream_loader_reads_processed_zarr(tmp_path) -> None:
    dates = pd.date_range("2020-01-01", periods=10)
    closes = np.tile(np.arange(100.0, 110.0)[:, None], (1, 2))
    values = np.zeros((10, 2, 1), dtype=np.float32)
    valid = np.ones((10, 2), dtype=bool)
    manifest = {
        "splits": {
            "train": {"start_idx": 0, "end_idx": 10},
            "val": {"start_idx": 0, "end_idx": 10},
            "test": {"start_idx": 0, "end_idx": 10},
        }
    }
    write_processed_dataset(
        tmp_path,
        values,
        valid,
        closes,
        dates,
        ("AAA", "BBB"),
        ("feature",),
        {"manifest": manifest, "normalization": {}},
    )

    dataset = load_forecast_window_dataset(tmp_path, "train", 1, max_horizon=2)

    assert len(dataset) == 8
    assert dataset[0]["features"].shape == (1, 2, 1)
    assert dataset[0]["targets"].shape == (2, 2)
