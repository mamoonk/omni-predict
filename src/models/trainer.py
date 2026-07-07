"""Training pipeline for LSTM and RandomForest models."""

from __future__ import annotations

import pickle
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.data_ingestion.cache import DataCache
from src.data_ingestion.fetcher import default_date_range, fetch_historical
from src.features.engineering import add_technical_indicators, get_feature_matrix
from src.models.ensemble import build_random_forest
from src.models.lstm_model import LOOKBACK_DAYS, build_lstm_model
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODELS_DIR = Path("models")
TRAINING_TIMEOUT_SECONDS = 20 * 60
DEFAULT_EPOCHS = 50


class TrainingTimeout(Exception):
    """Raised when training exceeds the allowed time limit."""


def _timeout_handler(signum, frame):  # noqa: ARG001
    raise TrainingTimeout("Training exceeded 20 minute limit")


def create_sequences(
    data: np.ndarray,
    lookback: int = LOOKBACK_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding window sequences for LSTM training."""
    x_list, y_list = [], []
    for i in range(lookback, len(data)):
        x_list.append(data[i - lookback : i])
        y_list.append(data[i, 3])  # Close is index 3 in feature matrix
    return np.array(x_list), np.array(y_list)


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error."""
    mask = y_true != 0
    if not mask.any():
        return float("inf")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Percentage of correct up/down direction predictions."""
    if len(y_true) < 2:
        return 0.0
    true_dir = np.diff(y_true) > 0
    pred_dir = np.diff(y_pred.flatten()) > 0
    return float(accuracy_score(true_dir, pred_dir))


def train_pipeline(
    symbol: str,
    epochs: int = DEFAULT_EPOCHS,
    models_dir: Path | str = MODELS_DIR,
) -> dict[str, Any]:
    """
    Full training pipeline for a given symbol.

    Returns:
        Dictionary with evaluation metrics and saved model paths.
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    start, end = default_date_range(years=5)
    cache = DataCache()
    df = cache.get_or_fetch(symbol, "1d", start, end, fetch_historical)
    features_df = get_feature_matrix(df)
    feature_values = features_df.values.astype(np.float32)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(feature_values)

    x_all, y_all = create_sequences(scaled, LOOKBACK_DAYS)
    split_idx = int(len(x_all) * 0.8)
    x_train, x_test = x_all[:split_idx], x_all[split_idx:]
    y_train, y_test = y_all[:split_idx], y_all[split_idx:]

    n_features = x_train.shape[2]
    model = build_lstm_model(n_features, LOOKBACK_DAYS)

    lstm_path = models_dir / f"{symbol.upper()}_lstm.keras"
    checkpoint = ModelCheckpoint(
        str(lstm_path), monitor="val_loss", save_best_only=True, verbose=0
    )
    early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    use_timeout = hasattr(signal, "SIGALRM")
    if use_timeout:
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(TRAINING_TIMEOUT_SECONDS)

    start_time = time.time()
    try:
        history = model.fit(
            x_train,
            y_train,
            validation_split=0.1,
            epochs=epochs,
            batch_size=32,
            callbacks=[early_stop, checkpoint],
            verbose=1,
        )
    except TrainingTimeout:
        logger.warning("Training timeout; reducing epochs to 10")
        model = build_lstm_model(n_features, LOOKBACK_DAYS)
        history = model.fit(
            x_train, y_train, validation_split=0.1, epochs=10, batch_size=32, verbose=1
        )
        model.save(str(lstm_path))
    finally:
        if use_timeout:
            signal.alarm(0)

    if not lstm_path.exists():
        model.save(str(lstm_path))

    y_pred = model.predict(x_test, verbose=0).flatten()
    test_mape = mape(y_test, y_pred)
    test_dir_acc = directional_accuracy(y_test, y_pred)

    scaler_path = models_dir / f"{symbol.upper()}_scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump({"scaler": scaler, "feature_columns": list(features_df.columns)}, f)

    # RandomForest for trend classification
    close_idx = list(features_df.columns).index("Close")
    rf_features = scaled[LOOKBACK_DAYS:, :]
    rf_labels = (np.diff(scaled[LOOKBACK_DAYS:, close_idx]) > 0).astype(int)
    rf_x = rf_features[:-1]

    rf_split = int(len(rf_x) * 0.8)
    rf_model = build_random_forest()
    rf_model.fit(rf_x[:rf_split], rf_labels[:rf_split])
    rf_pred = rf_model.predict(rf_x[rf_split:])
    rf_acc = float(accuracy_score(rf_labels[rf_split:], rf_pred))

    rf_path = models_dir / f"{symbol.upper()}_rf.pkl"
    with open(rf_path, "wb") as f:
        pickle.dump(rf_model, f)

    elapsed = time.time() - start_time
    metrics = {
        "symbol": symbol.upper(),
        "mape": round(test_mape, 4),
        "directional_accuracy": round(test_dir_acc, 4),
        "rf_accuracy": round(rf_acc, 4),
        "epochs_run": len(history.history.get("loss", [])),
        "training_seconds": round(elapsed, 2),
        "lstm_path": str(lstm_path),
        "scaler_path": str(scaler_path),
        "rf_path": str(rf_path),
    }
    logger.info("Training complete for %s: %s", symbol, metrics)
    return metrics
