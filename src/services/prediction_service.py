"""Prediction inference service."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
from tensorflow.keras.models import load_model

from src.models.lstm_model import LOOKBACK_DAYS
from src.services.data_service import DataService
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODELS_DIR = Path(os.getenv("MODEL_PATH", "models"))


class PredictionService:
    """Loads trained models and generates forecasts."""

    def __init__(self, models_dir: Path | str = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.data_service = DataService()
        self._model_cache: dict[str, Any] = {}
        self._scaler_cache: dict[str, Any] = {}
        self._rf_cache: dict[str, Any] = {}

    def _load_lstm(self, symbol: str):
        key = symbol.upper()
        if key not in self._model_cache:
            path = self.models_dir / f"{key}_lstm.keras"
            if not path.exists():
                legacy = self.models_dir / f"{key}_lstm.h5"
                path = legacy if legacy.exists() else path
            if not path.exists():
                raise FileNotFoundError(f"No LSTM model found for {symbol} at {path}")
            self._model_cache[key] = load_model(str(path), compile=False)
        return self._model_cache[key]

    def _load_scaler(self, symbol: str) -> dict:
        key = symbol.upper()
        if key not in self._scaler_cache:
            path = self.models_dir / f"{key}_scaler.pkl"
            if not path.exists():
                raise FileNotFoundError(f"No scaler found for {symbol} at {path}")
            with open(path, "rb") as f:
                self._scaler_cache[key] = pickle.load(f)
        return self._scaler_cache[key]

    def _load_rf(self, symbol: str):
        key = symbol.upper()
        if key not in self._rf_cache:
            path = self.models_dir / f"{key}_rf.pkl"
            if not path.exists():
                return None
            with open(path, "rb") as f:
                self._rf_cache[key] = pickle.load(f)
        return self._rf_cache[key]

    def _determine_signal(
        self,
        current_price: float,
        predicted_price: float,
        rf_model,
        last_features: np.ndarray,
    ) -> str:
        pct_change = (predicted_price - current_price) / current_price * 100
        rf_up = None
        if rf_model is not None:
            rf_up = rf_model.predict(last_features.reshape(1, -1))[0]

        if pct_change > 1.0 and (rf_up is None or rf_up == 1):
            return "BUY"
        if pct_change < -1.0 and (rf_up is None or rf_up == 0):
            return "SELL"
        return "HOLD"

    def predict(self, symbol: str, horizon: int = 7) -> dict[str, Any]:
        """
        Generate multi-day price forecast and trading signal.

        Returns:
            Dict matching PredictionResponse fields.
        """
        symbol = symbol.upper()
        features_df = self.data_service.get_features(symbol)
        if len(features_df) < LOOKBACK_DAYS + horizon:
            raise ValueError(
                f"Insufficient data for {symbol}. Need at least "
                f"{LOOKBACK_DAYS + horizon} rows."
            )

        scaler_data = self._load_scaler(symbol)
        scaler = scaler_data["scaler"]
        feature_cols = scaler_data.get("feature_columns", list(features_df.columns))

        aligned = features_df[feature_cols]
        scaled = scaler.transform(aligned.values.astype(np.float32))
        model = self._load_lstm(symbol)
        rf_model = self._load_rf(symbol)

        close_idx = list(feature_cols).index("Close")
        window = scaled[-LOOKBACK_DAYS:].copy()
        predicted_prices: List[float] = []
        predictions_scaled: List[float] = []

        for _ in range(horizon):
            x = window.reshape(1, LOOKBACK_DAYS, len(feature_cols))
            pred_scaled = float(model.predict(x, verbose=0)[0, 0])
            predictions_scaled.append(pred_scaled)

            next_row = window[-1].copy()
            next_row[close_idx] = pred_scaled
            window = np.vstack([window[1:], next_row])

        close_min = scaler.data_min_[close_idx]
        close_range = scaler.data_range_[close_idx]
        for pred_scaled in predictions_scaled:
            price = pred_scaled * close_range + close_min
            predicted_prices.append(round(float(price), 2))

        current_price = float(aligned["Close"].iloc[-1])
        confidence = max(0.0, min(100.0, 100.0 - abs(predictions_scaled[0] - scaled[-1, close_idx]) * 50))
        signal = self._determine_signal(
            current_price,
            predicted_prices[0],
            rf_model,
            scaled[-1],
        )

        historical = [
            {"date": idx.strftime("%Y-%m-%d"), "close": round(float(row["Close"]), 2)}
            for idx, row in features_df.tail(90).iterrows()
        ]

        return {
            "symbol": symbol,
            "predicted_prices": predicted_prices,
            "confidence_score": round(confidence, 2),
            "signal": signal,
            "historical": historical,
            "disclaimer": "Not financial advice. For educational purposes only.",
        }
