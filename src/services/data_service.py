"""Data orchestration service."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from src.data_ingestion.cache import DataCache
from src.data_ingestion.fetcher import fetch_historical
from src.features.engineering import add_technical_indicators, get_feature_matrix


class DataService:
    """Orchestrates data fetching, caching, and feature engineering."""

    def __init__(self) -> None:
        self.cache = DataCache()

    def get_ohlcv(
        self,
        symbol: str,
        days: int = 365 * 5,
        interval: str = "1d",
    ) -> pd.DataFrame:
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        return self.cache.get_or_fetch(symbol, interval, start, end, fetch_historical)

    def get_features(self, symbol: str, days: int = 365) -> pd.DataFrame:
        df = self.get_ohlcv(symbol, days=days)
        return get_feature_matrix(df)

    def get_indicators(self, symbol: str, days: int = 365) -> pd.DataFrame:
        df = self.get_ohlcv(symbol, days=days)
        return add_technical_indicators(df)
