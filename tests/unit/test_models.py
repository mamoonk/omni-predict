"""Unit tests for ML models."""

import numpy as np
import pytest

from src.models.ensemble import build_gradient_boosting, build_random_forest
from src.models.lstm_model import LOOKBACK_DAYS, build_lstm_model


def test_build_lstm_model():
    model = build_lstm_model(n_features=11, lookback=LOOKBACK_DAYS)
    assert model.input_shape == (None, LOOKBACK_DAYS, 11)
    x = np.random.rand(2, LOOKBACK_DAYS, 11).astype(np.float32)
    pred = model.predict(x, verbose=0)
    assert pred.shape == (2, 1)


def test_build_random_forest():
    rf = build_random_forest()
    x = np.random.rand(50, 11)
    y = (np.random.rand(50) > 0.5).astype(int)
    rf.fit(x, y)
    assert rf.predict(x[:5]).shape == (5,)


def test_build_gradient_boosting():
    gb = build_gradient_boosting()
    x = np.random.rand(50, 11)
    y = (np.random.rand(50) > 0.5).astype(int)
    gb.fit(x, y)
    assert gb.predict(x[:5]).shape == (5,)
