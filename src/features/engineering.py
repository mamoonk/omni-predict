"""Technical indicator feature engineering using pandas-ta."""

from __future__ import annotations

import pandas as pd
import pandas_ta as ta

FEATURE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "RSI",
    "MACD",
    "MACD_signal",
    "SMA_20",
    "EMA_20",
    "BB_upper",
    "BB_lower",
]


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to an OHLCV DataFrame.

    Args:
        df: DataFrame with Open, High, Low, Close, Volume columns.

    Returns:
        DataFrame with indicator columns appended.
    """
    result = df.copy()

    result["RSI"] = ta.rsi(result["Close"], length=14)
    macd = ta.macd(result["Close"], fast=12, slow=26, signal=9)
    if macd is not None:
        result["MACD"] = macd.iloc[:, 0]
        result["MACD_signal"] = macd.iloc[:, 2]
    else:
        result["MACD"] = float("nan")
        result["MACD_signal"] = float("nan")

    result["SMA_20"] = ta.sma(result["Close"], length=20)
    result["EMA_20"] = ta.ema(result["Close"], length=20)
    bbands = ta.bbands(result["Close"], length=20, std=2)
    if bbands is not None:
        result["BB_upper"] = bbands.iloc[:, 2]
        result["BB_lower"] = bbands.iloc[:, 0]
    else:
        result["BB_upper"] = float("nan")
        result["BB_lower"] = float("nan")

    result = result.ffill().dropna()
    return result


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the feature columns used for model training."""
    enriched = add_technical_indicators(df)
    available = [col for col in FEATURE_COLUMNS if col in enriched.columns]
    return enriched[available]
