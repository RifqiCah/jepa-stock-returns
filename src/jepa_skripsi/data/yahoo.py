"""Yahoo Finance OHLCV download and local raw-data storage."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import time
from typing import Any, Callable, Iterable

import pandas as pd

OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
ACTION_COLUMNS = ("Dividends", "Stock Splits")


def normalize_ticker(value: str, market: str, id_suffix: str = ".JK") -> str:
    """Normalize a candidate ticker, adding the IDX suffix when needed."""
    ticker = value.strip().upper()
    if not ticker:
        raise ValueError("Ticker cannot be blank.")
    if market not in {"us", "id"}:
        raise ValueError(f"Unknown market: {market}")
    if market == "id" and not ticker.endswith(id_suffix.upper()):
        ticker = f"{ticker}{id_suffix.upper()}"
    if any(char in ticker for char in ("/", "\\", "\0")):
        raise ValueError(f"Ticker contains a path separator: {value!r}")
    return ticker


def read_candidate_tickers(
    path: str | Path, market: str, id_suffix: str = ".JK"
) -> list[str]:
    """Read a CSV containing a `ticker` column and reject duplicates."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Candidate ticker file not found: {path}. "
            "Create a CSV with a `ticker` column before downloading."
        )
    frame = pd.read_csv(path, dtype={"ticker": "string"}, keep_default_na=False)
    if "ticker" not in frame.columns:
        raise ValueError(f"{path} must contain a 'ticker' column.")
    tickers = []
    for value in frame["ticker"].astype("string").str.strip():
        if value:
            tickers.append(normalize_ticker(str(value), market, id_suffix))
    if not tickers:
        raise ValueError(f"No candidate tickers found in {path}.")
    if len(tickers) != len(set(tickers)):
        raise ValueError(f"Duplicate tickers found in {path}.")
    return tickers


def _column_name(column: Any) -> str:
    parts = column if isinstance(column, tuple) else (column,)
    known = (*OHLCV_COLUMNS, *ACTION_COLUMNS, "Adj Close")
    for part in parts:
        name = str(part).strip()
        for candidate in known:
            if name.casefold() == candidate.casefold():
                return candidate
    return str(parts[-1]).strip()


def normalize_yahoo_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance columns and return sorted daily OHLCV/action columns."""
    if frame.empty:
        return pd.DataFrame(columns=[*OHLCV_COLUMNS, *ACTION_COLUMNS])

    normalized = frame.copy()
    normalized.columns = [_column_name(column) for column in normalized.columns]
    normalized = normalized.loc[:, ~normalized.columns.duplicated()]

    missing = [column for column in OHLCV_COLUMNS if column not in normalized]
    if missing:
        raise ValueError(f"Yahoo response is missing required columns: {missing}")

    index = pd.DatetimeIndex(pd.to_datetime(normalized.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    index = index.normalize()
    if index.has_duplicates:
        raise ValueError("Yahoo response contains duplicate trading dates.")
    normalized.index = index
    normalized.index.name = "Date"

    selected = list(OHLCV_COLUMNS)
    selected.extend(column for column in ACTION_COLUMNS if column in normalized)
    if "Adj Close" in normalized:
        selected.append("Adj Close")
    normalized = normalized.loc[:, selected].sort_index()
    for column in selected:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    return normalized


def _default_download_function() -> Callable[..., pd.DataFrame]:
    try:
        yfinance = import_module("yfinance")
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is required for downloading. Install project dependencies "
            "with `python -m pip install -r requirements-data.txt`."
        ) from exc
    return yfinance.download


def _extract_ticker_frame(
    response: pd.DataFrame, ticker: str, batch_tickers: list[str]
) -> pd.DataFrame:
    if response.empty:
        return pd.DataFrame()
    if isinstance(response.columns, pd.MultiIndex):
        for level in range(response.columns.nlevels):
            values = response.columns.get_level_values(level).astype(str)
            if ticker in values:
                return response.xs(ticker, axis=1, level=level, drop_level=True)
        return pd.DataFrame()
    if len(batch_tickers) == 1:
        return response
    return pd.DataFrame()


def _has_valid_ohlcv(bars: pd.DataFrame) -> bool:
    if bars.empty:
        return False
    valid = (
        pd.to_numeric(bars["Close"], errors="coerce").gt(0)
        & pd.to_numeric(bars["Volume"], errors="coerce").ge(0)
    )
    return bool(valid.any())


def download_market_data(
    tickers: Iterable[str],
    start_date: str,
    end_date_inclusive: str,
    output_dir: str | Path,
    *,
    auto_adjust: bool = False,
    actions: bool = True,
    force: bool = False,
    download_function: Callable[..., pd.DataFrame] | None = None,
    batch_size: int = 100,
    pause_seconds: float = 1.0,
) -> pd.DataFrame:
    """Download ticker batches to CSV; end date is inclusive in this API.

    yfinance uses an exclusive `end` boundary, so one day is added before
    making the request. Failed empty responses are recorded in the status
    table and returned to the caller for explicit handling.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    download = download_function or _default_download_function()
    start = pd.Timestamp(start_date).date()
    end_inclusive = pd.Timestamp(end_date_inclusive).date()
    if auto_adjust:
        raise ValueError(
            "This experiment uses split-adjusted prices without dividends; "
            "auto_adjust must be False."
        )
    if end_inclusive < start:
        raise ValueError("end_date_inclusive must be on or after start_date.")
    if batch_size <= 0 or pause_seconds < 0:
        raise ValueError("batch_size must be positive and pause_seconds nonnegative.")
    end_exclusive = (pd.Timestamp(end_inclusive) + pd.Timedelta(days=1)).date()

    rows: list[dict[str, object]] = []
    pending: list[str] = []
    for ticker in tickers:
        output_path = output_dir / f"{ticker}.csv"
        if output_path.exists() and not force:
            cached_bars = read_ohlcv_csv(output_path)
            if not _has_valid_ohlcv(cached_bars):
                pending.append(ticker)
                continue
            rows.append(
                {
                    "ticker": ticker,
                    "status": "cached",
                    "rows": len(cached_bars),
                    "first_date": (
                        cached_bars.index.min().date().isoformat()
                        if len(cached_bars)
                        else ""
                    ),
                    "last_date": (
                        cached_bars.index.max().date().isoformat()
                        if len(cached_bars)
                        else ""
                    ),
                }
            )
            continue
        pending.append(ticker)

    batches = [
        pending[offset : offset + batch_size]
        for offset in range(0, len(pending), batch_size)
    ]
    for batch_index, batch in enumerate(batches):
        response = download(
            tickers=batch,
            start=start.isoformat(),
            end=end_exclusive.isoformat(),
            auto_adjust=auto_adjust,
            actions=actions,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        for ticker in batch:
            bars = normalize_yahoo_frame(
                _extract_ticker_frame(response, ticker, batch)
            )
            if not _has_valid_ohlcv(bars):
                rows.append(
                    {
                        "ticker": ticker,
                        "status": "no_data",
                        "rows": 0,
                        "first_date": "",
                        "last_date": "",
                    }
                )
                continue

            output_path = output_dir / f"{ticker}.csv"
            bars.to_csv(output_path, index_label="Date", date_format="%Y-%m-%d")
            rows.append(
                {
                    "ticker": ticker,
                    "status": "downloaded",
                    "rows": len(bars),
                    "first_date": bars.index.min().date().isoformat(),
                    "last_date": bars.index.max().date().isoformat(),
                }
            )
        if batch_index + 1 < len(batches) and pause_seconds:
            time.sleep(pause_seconds)

    status = pd.DataFrame(rows)
    status.to_csv(output_dir / "download_status.csv", index=False)
    return status


def read_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Load a raw CSV previously written by `download_market_data`."""
    frame = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return normalize_yahoo_frame(frame)
