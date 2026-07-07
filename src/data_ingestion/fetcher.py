"""Historical OHLCV data fetcher with yfinance and Polygon support."""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Optional

import httpx
import pandas as pd
import yfinance as yf

from src.utils.logger import get_logger

logger = get_logger(__name__)

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
MAX_RETRIES = 3
BACKOFF_BASE = 2


class FetchError(Exception):
    """Raised when data fetching fails after retries."""


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DataFrame has standard OHLCV columns and datetime index."""
    if df.empty:
        raise FetchError("No data returned for the requested symbol and date range.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    missing = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing:
        raise FetchError(f"Missing expected columns: {missing}")

    df = df[OHLCV_COLUMNS].copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df


def _fetch_yfinance(
    symbol: str,
    start: str,
    end: str,
    interval: str,
) -> pd.DataFrame:
    """Fetch OHLCV data using yfinance."""
    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start, end=end, interval=interval, auto_adjust=False)
    return _normalize_dataframe(df)


def _fetch_polygon(
    symbol: str,
    start: str,
    end: str,
    interval: str,
) -> pd.DataFrame:
    """Fetch OHLCV data from Polygon.io REST API."""
    api_key = os.getenv("POLYGON_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise FetchError("POLYGON_API_KEY is not configured.")

    multiplier = 1
    timespan = "day"
    if interval in ("1h", "60m"):
        timespan = "hour"
    elif interval == "1wk":
        timespan = "week"

    url = (
        f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/"
        f"{multiplier}/{timespan}/{start}/{end}"
    )
    params = {"adjusted": "true", "sort": "asc", "apiKey": api_key}

    with httpx.Client(timeout=30.0) as client:
        response = client.get(url, params=params)

    if response.status_code == 429:
        raise FetchError("Rate limit exceeded (429)")

    response.raise_for_status()
    payload = response.json()
    results = payload.get("results", [])
    if not results:
        raise FetchError(f"No Polygon data for symbol {symbol}")

    records = [
        {
            "Date": pd.to_datetime(item["t"], unit="ms"),
            "Open": item["o"],
            "High": item["h"],
            "Low": item["l"],
            "Close": item["c"],
            "Volume": item["v"],
        }
        for item in results
    ]
    df = pd.DataFrame(records).set_index("Date")
    return _normalize_dataframe(df)


def fetch_historical(
    symbol: str,
    start: str,
    end: str,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Fetch historical OHLCV data for a symbol.

    Args:
        symbol: Ticker symbol (e.g. AAPL).
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).
        interval: Data interval (1d, 1h, etc.).

    Returns:
        DataFrame indexed by datetime with OHLCV columns.
    """
    use_premium = os.getenv("USE_PREMIUM_DATA", "false").lower() == "true"
    provider = "polygon" if use_premium else os.getenv("DATA_API_PROVIDER", "yfinance").lower()
    symbol = symbol.upper().strip()
    logger.info("Fetching %s data from %s to %s via %s", symbol, start, end, provider)

    last_error: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if provider == "polygon":
                return _fetch_polygon(symbol, start, end, interval)
            return _fetch_yfinance(symbol, start, end, interval)
        except FetchError as exc:
            if "429" in str(exc):
                logger.warning("Rate limit hit; sleeping 60s before retry")
                time.sleep(60)
            last_error = exc
        except Exception as exc:
            last_error = exc
            logger.warning("Fetch attempt %d failed: %s", attempt, exc)

        if attempt < MAX_RETRIES:
            sleep_seconds = BACKOFF_BASE ** attempt
            logger.info("Retrying in %d seconds...", sleep_seconds)
            time.sleep(sleep_seconds)

    raise FetchError(f"Failed to fetch {symbol} after {MAX_RETRIES} attempts: {last_error}")


def default_date_range(years: int = 5) -> tuple[str, str]:
    """Return a default start/end date range ending today."""
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now().replace(year=datetime.now().year - years)).strftime("%Y-%m-%d")
    return start, end
