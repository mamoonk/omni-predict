#!/usr/bin/env python
"""CLI script to train models for a given ticker symbol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from src.models.trainer import train_pipeline
from src.utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LSTM and RF models for a symbol")
    parser.add_argument("--symbol", type=str, default="AAPL", help="Ticker symbol")
    parser.add_argument("--epochs", type=int, default=50, help="Max training epochs")
    parser.add_argument(
        "--models-dir", type=str, default="models", help="Directory to save models"
    )
    args = parser.parse_args()

    logger.info("Starting training for %s", args.symbol)
    metrics = train_pipeline(args.symbol, epochs=args.epochs, models_dir=args.models_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
