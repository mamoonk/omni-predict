# Stocks & Futures Predictor

ML-powered stock price prediction application built with FastAPI, TensorFlow, and Streamlit.

## Features

- Historical OHLCV data ingestion via **yfinance** (Polygon.io stub for future migration)
- Technical indicators (RSI, MACD, SMA, EMA, Bollinger Bands) via **pandas-ta**
- LSTM regression + RandomForest trend classification
- JWT-authenticated REST API
- Streamlit dashboard with charts, forecasts, and watchlist
- Docker Compose deployment with PostgreSQL

## Quick Start (Local)

### 1. Clone and set up environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `JWT_SECRET_KEY` to a secure random value.

### 2. Train a model

```powershell
python scripts/train.py --symbol AAPL --epochs 20
```

Models are saved to `models/` (e.g. `AAPL_lstm.h5`, `AAPL_scaler.pkl`, `AAPL_rf.pkl`).

### 3. Start the API

```powershell
uvicorn src.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

### 4. Start the Streamlit dashboard

```powershell
streamlit run src/streamlit_app/dashboard.py
```

Dashboard: http://localhost:8501

## Docker

```powershell
copy .env.example .env
docker-compose up --build
```

- API: http://localhost:8000
- Streamlit: http://localhost:8501
- PostgreSQL: localhost:5432

Ensure models are trained and mounted in `./models` before requesting predictions.

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DATA_API_PROVIDER` | `yfinance` or `polygon` | `yfinance` |
| `POLYGON_API_KEY` | Polygon.io API key | — |
| `DATABASE_URL` | PostgreSQL or SQLite URL | SQLite fallback |
| `JWT_SECRET_KEY` | Secret for JWT signing | required |
| `API_BASE_URL` | API URL for Streamlit | `http://localhost:8000` |
| `USE_PREMIUM_DATA` | Enable premium data providers | `false` |

## Model Architecture

- **LSTM**: 3 layers × 50 units, Dropout 0.2, 60-day lookback, predicts next-day close
- **RandomForest**: Binary Up/Down trend classifier on scaled features
- **Metrics**: MAPE and directional accuracy on chronological 80/20 test split

## Data Sources

- **Development**: yfinance (free daily data)
- **Production migration**: Set `DATA_API_PROVIDER=polygon` and provide `POLYGON_API_KEY`

## Testing

```powershell
pytest tests/ -v --cov=src --cov-report=term-missing
```

## Disclaimer

This application is for **educational purposes only**. It does not constitute financial advice.

## Project Structure

```
src/
├── data_ingestion/   # yfinance fetcher + Parquet cache
├── features/         # pandas-ta indicators
├── models/           # LSTM, RF, training pipeline
├── api/              # FastAPI routes + schemas
├── services/         # Data and prediction services
├── streamlit_app/    # Dashboard UI
└── db/               # SQLAlchemy models
```

See [CODING_AGENT_PLAN.md](CODING_AGENT_PLAN.md) for the full autonomous build specification.
