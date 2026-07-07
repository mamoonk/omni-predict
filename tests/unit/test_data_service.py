"""Unit tests for data service."""

from unittest.mock import patch

import pandas as pd

from src.services.data_service import DataService


@patch("src.services.data_service.DataCache.get_or_fetch")
def test_get_ohlcv(mock_fetch):
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    mock_fetch.return_value = pd.DataFrame(
        {"Open": [1]*10, "High": [2]*10, "Low": [0.5]*10,
         "Close": [1.5]*10, "Volume": [1000]*10},
        index=dates,
    )
    svc = DataService()
    df = svc.get_ohlcv("AAPL")
    assert len(df) == 10
    mock_fetch.assert_called_once()
