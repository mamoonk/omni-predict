"""LSTM model architecture for stock price prediction."""

from __future__ import annotations

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Model

LOOKBACK_DAYS = 60


def build_lstm_model(n_features: int, lookback: int = LOOKBACK_DAYS) -> Model:
    """
    Build a 3-layer LSTM model for next-day close prediction.

    Args:
        n_features: Number of input features per timestep.
        lookback: Number of timesteps in each sequence.

    Returns:
        Compiled Keras model.
    """
    model = Sequential(
        [
            LSTM(50, return_sequences=True, input_shape=(lookback, n_features)),
            Dropout(0.2),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model
