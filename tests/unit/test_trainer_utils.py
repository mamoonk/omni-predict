"""Unit tests for trainer utilities."""

import numpy as np

from src.models.trainer import create_sequences, directional_accuracy, mape


def test_create_sequences():
    data = np.arange(120).reshape(60, 2).astype(np.float32)
    data = np.column_stack([data, data[:, 0], data[:, 1]])  # 4 features
    x, y = create_sequences(data, lookback=10)
    assert x.shape[0] == len(data) - 10
    assert x.shape[1] == 10
    assert len(y) == len(data) - 10


def test_mape():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])
    result = mape(y_true, y_pred)
    assert result > 0


def test_directional_accuracy():
    y_true = np.array([100.0, 110.0, 105.0, 115.0])
    y_pred = np.array([102.0, 108.0, 107.0, 112.0])
    acc = directional_accuracy(y_true, y_pred)
    assert 0 <= acc <= 1
