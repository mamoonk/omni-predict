"""Unit tests for feature engineering."""

import pandas as pd
import pytest

from src.features.engineering import FEATURE_COLUMNS, add_technical_indicators


@pytest.fixture
def ohlcv_df() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    import numpy as np

    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(100))
    return pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.random.randint(1_000_000, 5_000_000, 100),
        },
        index=dates,
    )


def test_add_technical_indicators(ohlcv_df):
    result = add_technical_indicators(ohlcv_df)
    for col in ["RSI", "MACD", "MACD_signal", "SMA_20", "EMA_20", "BB_upper", "BB_lower"]:
        assert col in result.columns
    assert result.isna().sum().sum() == 0
    assert len(result) > 0
