"""Discover current stock symbols from exchange-maintained directories."""

from __future__ import annotations

import csv
import io
import json
import re
import time
from http.cookiejar import CookieJar
from typing import Any, Callable, Mapping
from urllib.parse import quote, urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener, urlopen

import pandas as pd

from .yahoo import normalize_ticker

NASDAQ_LISTED_URL = (
    "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt"
)
OTHER_LISTED_URL = (
    "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
)
IDX_HOME_URL = "https://www.idx.id/id"
IDX_PROFILES_URL = (
    "https://www.idx.id/primary/ListedCompany/"
    "GetCompanyProfiles?start=0&length=10000"
)
_NON_COMMON_SECURITY = re.compile(
    r"\b("
    r"etfs?|etns?|funds?|warrants?|rights?|units?|preferred|pfd|"
    r"depositary|dep\s+shs|preference|"
    r"\d+(?:\.\d+)?%\s+series\s+[a-z]|trust\s+[ivxlcdm]+|"
    r"notes?|bonds?|debentures?|subscription|when issued|"
    r"contingent value|cvrs?"
    r")\b",
    flags=re.IGNORECASE,
)


def _read_nasdaq_directory(text: str) -> pd.DataFrame:
    rows = list(csv.reader(io.StringIO(text), delimiter="|"))
    if not rows:
        raise ValueError("Nasdaq Trader returned an empty symbol directory.")
    header = rows[0]
    data_rows = [
        row
        for row in rows[1:]
        if row
        and not row[0].startswith("File Creation Time")
        and len(row) == len(header)
    ]
    return pd.DataFrame(data_rows, columns=header, dtype="string")


def _is_common_stock(name: str, etf_flag: str) -> bool:
    return (
        pd.notna(name)
        and pd.notna(etf_flag)
        and str(etf_flag).upper() != "Y"
        and _NON_COMMON_SECURITY.search(str(name)) is None
    )


def parse_us_symbol_directories(
    nasdaq_listed: str, other_listed: str
) -> pd.DataFrame:
    """Combine Nasdaq, NYSE, and NYSE American active common-stock symbols."""
    nasdaq = _read_nasdaq_directory(nasdaq_listed)
    other = _read_nasdaq_directory(other_listed)
    required_nasdaq = {"Symbol", "Security Name", "Test Issue", "ETF"}
    required_other = {
        "Exchange",
        "NASDAQ Symbol",
        "Security Name",
        "Test Issue",
        "ETF",
    }
    if not required_nasdaq.issubset(nasdaq.columns):
        raise ValueError("Nasdaq-listed directory has an unexpected schema.")
    if not required_other.issubset(other.columns):
        raise ValueError("Other-listed directory has an unexpected schema.")

    nasdaq = nasdaq.loc[
        (nasdaq["Test Issue"] == "N")
        & nasdaq.apply(
            lambda row: _is_common_stock(row["Security Name"], row["ETF"]),
            axis=1,
        ),
        ["Symbol", "Security Name"],
    ].rename(columns={"Symbol": "ticker", "Security Name": "security_name"})
    other = other.loc[
        other["Exchange"].isin(["N", "A"])
        & (other["Test Issue"] == "N")
        & other.apply(
            lambda row: _is_common_stock(row["Security Name"], row["ETF"]),
            axis=1,
        ),
        ["NASDAQ Symbol", "Security Name", "Exchange"],
    ].rename(
        columns={
            "NASDAQ Symbol": "ticker",
            "Security Name": "security_name",
            "Exchange": "exchange_code",
        }
    )
    nasdaq["exchange_code"] = "NASDAQ"
    combined = pd.concat([nasdaq, other], ignore_index=True)
    combined["ticker"] = (
        combined["ticker"].str.strip().str.upper().str.replace(".", "-", regex=False)
    )
    combined = combined.loc[
        combined["ticker"].notna() & combined["ticker"].ne("")
    ]
    combined = combined.drop_duplicates(subset=["ticker"], keep="first")
    combined["exchange"] = combined["exchange_code"].map(
        {"NASDAQ": "NASDAQ", "N": "NYSE", "A": "NYSE American"}
    )
    combined = combined.drop(columns="exchange_code")
    return combined.sort_values("ticker").reset_index(drop=True)


def parse_idx_company_profiles(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse the IDX listed-company profile response."""
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError("IDX returned no listed-company profiles.")
    rows = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if item.get("EfekEmiten_Saham") is False:
            continue
        code = item.get("KodeEmiten")
        name = item.get("NamaEmiten")
        if code and name:
            listing_date = pd.to_datetime(
                item.get("TanggalPencatatan"), errors="coerce"
            )
            rows.append(
                {
                    "ticker": normalize_ticker(str(code), "id"),
                    "security_name": str(name).strip(),
                    "exchange": "IDX",
                    "ipo_date": (
                        listing_date.strftime("%Y-%m-%d")
                        if pd.notna(listing_date)
                        else None
                    ),
                }
            )
    if not rows:
        raise ValueError("IDX profile response contained no usable tickers.")
    return (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["ticker"])
        .sort_values("ticker")
        .reset_index(drop=True)
    )


def _fetch_text(url: str) -> str:
    request = Request(url, headers={"User-Agent": "jepa-skripsi/0.1"})
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8-sig")


def fetch_us_candidate_tickers(
    fetch_text: Callable[[str], str] = _fetch_text,
) -> pd.DataFrame:
    """Fetch current common-stock symbols from Nasdaq Trader directories."""
    return parse_us_symbol_directories(
        fetch_text(NASDAQ_LISTED_URL), fetch_text(OTHER_LISTED_URL)
    )


def fetch_idx_candidate_tickers() -> pd.DataFrame:
    """Fetch the current IDX company list using an IDX session cookie."""
    headers = {
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9,id;q=0.8",
        "Referer": "https://www.idx.co.id/",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/133.0.0.0 Safari/537.36"
        ),
        "X-Requested-With": "XMLHttpRequest",
    }
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    home_request = Request(IDX_HOME_URL, headers=headers)
    with opener.open(home_request, timeout=30):
        pass
    time.sleep(1)
    request = Request(IDX_PROFILES_URL, headers=headers)
    with opener.open(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return parse_idx_company_profiles(payload)


def fetch_yahoo_first_trade_date(
    ticker: str,
    chart_fetcher: Callable[[str], Mapping[str, Any]] | None = None,
) -> str | None:
    """Return Yahoo chart metadata's first-trade date for a ticker, if available."""
    if chart_fetcher is None:
        query = urlencode({"range": "1d", "interval": "1d"})
        url = (
            "https://query2.finance.yahoo.com/v8/finance/chart/"
            f"{quote(ticker, safe='')}?{query}"
        )
        request = Request(
            url,
            headers={"User-Agent": "jepa-skripsi/0.1"},
        )
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    else:
        payload = chart_fetcher(ticker)

    chart = payload.get("chart")
    if not isinstance(chart, dict):
        raise ValueError(f"Unexpected Yahoo chart response for {ticker}.")
    chart_error = chart.get("error")
    if isinstance(chart_error, dict):
        description = str(chart_error.get("description", ""))
        if "not found" in description.lower() or "no data" in description.lower():
            return None
        raise ValueError(f"Yahoo chart lookup failed for {ticker}: {description}")
    results = chart.get("result")
    if not isinstance(results, list) or not results:
        return None
    metadata = results[0].get("meta")
    if not isinstance(metadata, dict):
        raise ValueError(f"Yahoo chart response for {ticker} has no metadata.")
    first_trade_epoch = metadata.get("firstTradeDate")
    if first_trade_epoch is None:
        return None
    date = pd.to_datetime(
        first_trade_epoch, unit="s", utc=True, errors="coerce"
    )
    if pd.isna(date):
        return None
    return date.strftime("%Y-%m-%d")


def fetch_candidate_tickers(market: str) -> pd.DataFrame:
    """Fetch the current listed-stock candidate universe for a market."""
    if market == "us":
        return fetch_us_candidate_tickers()
    if market == "id":
        return fetch_idx_candidate_tickers()
    raise ValueError(f"Unknown market: {market}")
