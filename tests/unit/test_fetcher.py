"""Unit tests for data fetcher."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data_ingestion.fetcher import OHLCV_COLUMNS, FetchError, fetch_historical


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Volume": [1000000, 1100000, 1200000, 1300000, 1400000],
        },
        index=dates,
    )


@patch.dict("os.environ", {"DATA_API_PROVIDER": "yfinance"})
@patch("src.data_ingestion.fetcher.yf.Ticker")
def test_fetch_historical_returns_ohlcv(mock_ticker_cls, sample_ohlcv):
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = sample_ohlcv
    mock_ticker_cls.return_value = mock_ticker

    result = fetch_historical("AAPL", "2024-01-01", "2024-01-06", "1d")

    assert list(result.columns) == OHLCV_COLUMNS
    assert len(result) == 5
    mock_ticker.history.assert_called_once()


@patch.dict("os.environ", {"DATA_API_PROVIDER": "yfinance"})
@patch("src.data_ingestion.fetcher.yf.Ticker")
def test_fetch_historical_empty_raises(mock_ticker_cls):
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = pd.DataFrame()
    mock_ticker_cls.return_value = mock_ticker

    with pytest.raises(FetchError):
        fetch_historical("INVALID", "2024-01-01", "2024-01-06")
