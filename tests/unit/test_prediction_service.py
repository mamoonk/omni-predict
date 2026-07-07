"""Unit tests for prediction service."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.services.prediction_service import PredictionService


@pytest.fixture
def mock_features_df():
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    np.random.seed(0)
    close = 100 + np.cumsum(np.random.randn(100))
    df = pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.random.randint(1_000_000, 2_000_000, 100),
            "RSI": 50 + np.random.randn(100),
            "MACD": np.random.randn(100),
            "MACD_signal": np.random.randn(100),
            "SMA_20": close,
            "EMA_20": close,
            "BB_upper": close + 2,
            "BB_lower": close - 2,
        },
        index=dates,
    )
    return df


@patch.object(PredictionService, "_load_lstm")
@patch.object(PredictionService, "_load_scaler")
@patch.object(PredictionService, "_load_rf")
def test_predict_returns_expected_keys(
    mock_rf, mock_scaler, mock_lstm, mock_features_df, tmp_path
):
    service = PredictionService(models_dir=tmp_path)
    service.data_service.get_features = MagicMock(return_value=mock_features_df)

    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    cols = list(mock_features_df.columns)
    scaled = scaler.fit_transform(mock_features_df.values)
    mock_scaler.return_value = {"scaler": scaler, "feature_columns": cols}

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.5]])
    mock_lstm.return_value = mock_model
    mock_rf.return_value = None

    result = service.predict("AAPL", horizon=3)
    assert result["symbol"] == "AAPL"
    assert len(result["predicted_prices"]) == 3
    assert result["signal"] in ("BUY", "SELL", "HOLD")
    assert "confidence_score" in result
    assert "disclaimer" in result
