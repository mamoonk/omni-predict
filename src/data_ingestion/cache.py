"""Disk-based Parquet cache for OHLCV data."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_CACHE_DIR = Path("data/raw")


class DataCache:
    """Parquet disk cache with TTL based on interval type."""

    def __init__(self, cache_dir: Path | str = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(
        self,
        symbol: str,
        interval: str,
        start: str,
        end: str,
    ) -> str:
        raw = f"{symbol.upper()}_{interval}_{start}_{end}"
        digest = hashlib.md5(raw.encode()).hexdigest()[:12]
        return f"{symbol.upper()}_{interval}_{digest}"

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.parquet"

    def _ttl_for_interval(self, interval: str) -> timedelta:
        intraday = interval.endswith("m") or interval.endswith("h")
        return timedelta(hours=1) if intraday else timedelta(days=1)

    def get(
        self,
        symbol: str,
        interval: str,
        start: str,
        end: str,
    ) -> Optional[pd.DataFrame]:
        """Return cached DataFrame if present and not expired."""
        key = self._cache_key(symbol, interval, start, end)
        path = self._cache_path(key)
        if not path.exists():
            return None

        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        if datetime.now() - mtime > self._ttl_for_interval(interval):
            logger.info("Cache expired for %s", key)
            path.unlink(missing_ok=True)
            return None

        logger.info("Cache hit for %s", key)
        return pd.read_parquet(path)

    def set(
        self,
        symbol: str,
        interval: str,
        start: str,
        end: str,
        df: pd.DataFrame,
    ) -> None:
        """Persist DataFrame to cache."""
        key = self._cache_key(symbol, interval, start, end)
        path = self._cache_path(key)
        df.to_parquet(path)
        logger.info("Cached data for %s at %s", key, path)

    def get_or_fetch(
        self,
        symbol: str,
        interval: str,
        start: str,
        end: str,
        fetch_fn,
    ) -> pd.DataFrame:
        """Return cached data or fetch and cache."""
        cached = self.get(symbol, interval, start, end)
        if cached is not None:
            return cached

        df = fetch_fn(symbol, start, end, interval)
        self.set(symbol, interval, start, end, df)
        return df
