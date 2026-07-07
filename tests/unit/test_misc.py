"""Additional unit tests for coverage."""

from unittest.mock import patch

import pandas as pd
import pytest
from fastapi import HTTPException

from src.api.dependencies import authenticate_user, get_current_user, get_password_hash, verify_password
from src.data_ingestion.fetcher import default_date_range, fetch_historical
from src.features.engineering import get_feature_matrix
from src.db.database import get_database_url


def test_password_hash_roundtrip():
    hashed = get_password_hash("mypassword")
    assert verify_password("mypassword", hashed)
    assert not verify_password("wrong", hashed)


def test_default_date_range():
    start, end = default_date_range(years=2)
    assert start < end


def test_get_feature_matrix(ohlcv_df):
    result = get_feature_matrix(ohlcv_df)
    assert "RSI" in result.columns
    assert len(result) > 0


@pytest.fixture
def ohlcv_df():
    import numpy as np

    dates = pd.date_range("2023-01-01", periods=100, freq="D")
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


@patch.dict("os.environ", {"DATA_API_PROVIDER": "polygon", "POLYGON_API_KEY": "your_key_here"})
def test_fetch_polygon_no_key():
    from src.data_ingestion.fetcher import FetchError

    with pytest.raises(FetchError):
        fetch_historical("AAPL", "2024-01-01", "2024-01-06")


def test_get_database_url_sqlite_default():
    with patch.dict("os.environ", {"DATABASE_URL": "sqlite:///./test.db"}):
        url = get_database_url()
        assert url.startswith("sqlite")


@pytest.mark.asyncio
async def test_get_current_user_invalid_token(db_session):
    with pytest.raises(HTTPException):
        await get_current_user(token="invalid.token.here", db=db_session)
