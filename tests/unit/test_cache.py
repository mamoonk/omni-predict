"""Unit tests for data cache."""

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data_ingestion.cache import DataCache


@pytest.fixture
def cache(tmp_path: Path) -> DataCache:
    return DataCache(cache_dir=tmp_path)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    return pd.DataFrame(
        {
            "Open": [1, 2, 3],
            "High": [2, 3, 4],
            "Low": [0.5, 1.5, 2.5],
            "Close": [1.5, 2.5, 3.5],
            "Volume": [100, 200, 300],
        },
        index=dates,
    )


def test_cache_set_and_get(cache: DataCache, sample_df: pd.DataFrame):
    cache.set("AAPL", "1d", "2024-01-01", "2024-01-04", sample_df)
    result = cache.get("AAPL", "1d", "2024-01-01", "2024-01-04")
    assert result is not None
    assert len(result) == 3


def test_cache_miss(cache: DataCache):
    assert cache.get("MSFT", "1d", "2024-01-01", "2024-01-04") is None


def test_cache_expiry(cache: DataCache, sample_df: pd.DataFrame):
    cache.set("AAPL", "1d", "2024-01-01", "2024-01-04", sample_df)
    key = cache._cache_key("AAPL", "1d", "2024-01-01", "2024-01-04")
    path = cache._cache_path(key)
    old_time = (datetime.now() - timedelta(days=2)).timestamp()
    with patch("pathlib.Path.stat") as mock_stat:
        mock_stat.return_value.st_mtime = old_time
        assert cache.get("AAPL", "1d", "2024-01-01", "2024-01-04") is None
    assert path.exists() is False or cache.get("AAPL", "1d", "2024-01-01", "2024-01-04") is None


def test_get_or_fetch(tmp_path: Path):
    cache = DataCache(cache_dir=tmp_path)
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    df = pd.DataFrame(
        {
            "Open": [1, 2, 3],
            "High": [2, 3, 4],
            "Low": [0.5, 1.5, 2.5],
            "Close": [1.5, 2.5, 3.5],
            "Volume": [100, 200, 300],
        },
        index=dates,
    )
    fetch_fn = MagicMock(return_value=df)
    result = cache.get_or_fetch("AAPL", "1d", "2024-01-01", "2024-01-04", fetch_fn)
    assert len(result) == 3
    fetch_fn.assert_called_once()
    fetch_fn.reset_mock()
    result2 = cache.get_or_fetch("AAPL", "1d", "2024-01-01", "2024-01-04", fetch_fn)
    assert len(result2) == 3
    fetch_fn.assert_not_called()
