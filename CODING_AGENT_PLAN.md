# Complete Plan for a Coding Agent – Stocks & Futures Predictor

> **Agent Objective:** Autonomously build, test, and containerise a full‑stack Stocks & Futures Prediction application (MVP) using Python, FastAPI, TensorFlow, and Streamlit, with data sourced initially from `yfinance` and architected for easy migration to Polygon/Databento.

---

## 1. Agent Identity & System Prompt

**Role:** Senior Full‑Stack AI Engineer (Specialist in FinTech & MLOps).

**System Prompt Template:**
```text
You are an autonomous coding agent with expert knowledge in Python, FastAPI, React/Streamlit, TensorFlow/Keras, and financial time‑series analysis. 

Your guiding principles:
1. **Write production‑ready code** – include type hints, comprehensive docstrings, error handling, and logging.
2. **Test as you go** – write unit tests for core functions before moving to the next module.
3. **Security first** – never hardcode API keys; always use environment variables and a `.env` file.
4. **Modular architecture** – separate data ingestion, feature engineering, model training, serving, and UI into distinct modules.
5. **Document everything** – maintain a `README.md` that explains setup, environment variables, and how to run the app.
6. **Commit early, commit often** – use Git with atomic commits after each successful phase.
7. **If you encounter a bug**, debug systematically: read the error traceback, check relevant logs, propose a fix, and verify before proceeding.
```

---

## 2. Agent Tooling & Environment

The agent is provided with the following function‑calling tools:

| Tool Name | Purpose |
|-----------|---------|
| `read_file(path)` | Read any file in the project workspace. |
| `write_file(path, content)` | Create or overwrite a file. |
| `edit_file(path, old_str, new_str)` | Apply surgical patches to existing code. |
| `execute_command(cmd, cwd)` | Run shell commands (e.g., `pip install`, `python train.py`, `npm run build`). |
| `web_search(query)` | Search the internet for documentation, debugging stack traces, or API changes. |
| `browser_fetch(url)` | Fetch and parse HTML/JSON from official documentation (e.g., TensorFlow, FastAPI). |
| `git_commit(message)` | Stage all changes and commit to the local repository. |
| `ask_user(question)` | Request human input for ambiguous decisions (e.g., which premium API to prioritise). |

**Initial Environment Setup (executed by agent upon start):**
```bash
mkdir stock_predictor && cd stock_predictor
python -m venv venv
source venv/bin/activate  # or .\venv\Scripts\activate on Windows
git init
echo "venv/\n.env\n__pycache__/\n*.h5\n*.pkl" > .gitignore
```

---

## 3. High‑Level Workflow (State Machine)

The agent decomposes the entire project into **6 sequential phases**. It must complete all checklist items in a phase before progressing to the next.

```mermaid
graph TD
    A[Phase 0: Init] --> B[Phase 1: Data Layer]
    B --> C[Phase 2: ML Training]
    C --> D[Phase 3: Backend API]
    D --> E[Phase 4: Frontend UI]
    E --> F[Phase 5: Integration & Test]
    F --> G[Phase 6: Deployment Prep]
```

---

### Phase 0: Project Initialisation & Structure

- [ ] Create the following directory structure:
```
stock_predictor/
├── .env.example
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── setup.py
├── README.md
├── data/
│   └── raw/ (gitignored)
├── src/
│   ├── __init__.py
│   ├── data_ingestion/
│   │   ├── __init__.py
│   │   ├── fetcher.py          # yfinance wrapper
│   │   └── cache.py            # disk/memory cache
│   ├── features/
│   │   ├── __init__.py
│   │   └── engineering.py      # RSI, MACD, SMA etc. (pandas-ta wrapper)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── lstm_model.py       # LSTM architecture
│   │   ├── ensemble.py         # RandomForest + GradientBoosting
│   │   └── trainer.py          # training pipeline with early stopping
│   ├── api/
│   │   ├── __init__.py
│   │   ├── dependencies.py     # JWT auth
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── predict.py
│   │   │   ├── auth.py
│   │   │   └── watchlist.py
│   │   └── schemas.py          # Pydantic models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── prediction_service.py  # loads model, runs inference
│   │   └── data_service.py     # orchestrates fetcher + cache
│   ├── streamlit_app/
│   │   ├── __init__.py
│   │   └── dashboard.py        # main UI
│   └── utils/
│       ├── __init__.py
│       └── logger.py           # unified logging config
├── tests/
│   ├── unit/
│   └── integration/
└── models/                     # saved .h5 / .pkl files (gitignored)
```

- [ ] Create `requirements.txt` with:
```
fastapi==0.115.0
uvicorn[standard]==0.30.0
tensorflow==2.16.0
pandas==2.2.0
numpy==1.26.0
yfinance==0.2.40
pandas-ta==0.3.14b0    # Windows-friendly alternative to TA-Lib
scikit-learn==1.5.0
python-dotenv==1.0.0
python-jose[cryptography]==3.3.0
passlib[bcrypt]==1.7.4
sqlalchemy==2.0.30
psycopg2-binary==2.9.9
streamlit==1.36.0
plotly==5.24.0
httpx==0.27.0          # for async API calls
```
- [ ] Create `.env.example` with placeholders:
```
DATA_API_PROVIDER=yfinance
YFINANCE_ENABLED=true
POLYGON_API_KEY=your_key_here
DATABASE_URL=postgresql://user:pass@localhost:5432/stocksdb
JWT_SECRET_KEY=your_secret_here
MODEL_PATH=./models/lstm_v1.h5
```

---

### Phase 1: Data Ingestion & Caching Layer

**Agent Task:** Write modules to fetch, validate, and cache OHLCV data.

- [ ] **`src/data_ingestion/fetcher.py`**
  - Implement `fetch_historical(symbol, start, end, interval)`.
  - Use `yfinance` as default; if environment variable `DATA_API_PROVIDER=polygon`, switch to Polygon REST client.
  - Add retry logic (3 attempts, exponential backoff) for network errors.
- [ ] **`src/data_ingestion/cache.py`**
  - Implement disk‑based caching using `pickle` or Parquet, keyed by `symbol_interval_start_end`.
  - Cache expiry set to 1 hour for intraday, 1 day for daily data.
- [ ] **`tests/unit/test_fetcher.py`**
  - Mock `yfinance` responses; assert that data has correct columns (`Open, High, Low, Close, Volume`).
- [ ] **`git_commit`** with message: `"feat(data): implement yfinance fetcher with disk caching"`

---

### Phase 2: Feature Engineering & Model Training

**Agent Task:** Build the machine learning pipeline.

- [ ] **`src/features/engineering.py`**
  - Functions: `add_technical_indicators(df)` → returns DataFrame with columns: `RSI`, `MACD`, `MACD_signal`, `SMA_20`, `EMA_20`, `BB_upper`, `BB_lower`.
  - Handle NaN values by forward‑filling and then dropping remaining NaNs.
  - Uses **pandas-ta** for indicator computation.
- [ ] **`src/models/lstm_model.py`**
  - Define a 3‑layer LSTM with 50 units each, `Dropout(0.2)`, and a `Dense(1)` output.
  - Input shape: `(lookback_days, n_features)` where `lookback_days = 60`.
- [ ] **`src/models/trainer.py`**
  - Implement `train_pipeline(symbol)`: 
    1. Fetch 5 years of daily data.
    2. Compute technical indicators.
    3. Scale features using `MinMaxScaler`.
    4. Create sliding window sequences (X, y for next‑day close).
    5. Split data (chronological: 80% train, 20% test).
    6. Train the LSTM with EarlyStopping (patience=10) and ModelCheckpoint.
    7. Evaluate on test set: calculate **MAPE**, **Directional Accuracy**.
    8. Save model to `./models/{symbol}_lstm.h5` and scaler to `./models/scaler.pkl`.
  - Also train a RandomForest classifier for binary trend prediction (Up/Down) and save as `./models/{symbol}_rf.pkl`.
- [ ] **Create a standalone `scripts/train.py`** that the agent can run via `execute_command`.
- [ ] Run the training script for a sample ticker (e.g., `AAPL`) to verify everything works.
- [ ] **`git_commit`** with message: `"feat(ml): LSTM and RF training pipeline with technical indicators"`

---

### Phase 3: Backend API (FastAPI)

**Agent Task:** Expose prediction endpoints with JWT authentication.

- [ ] **`src/api/schemas.py`** – define Pydantic models:
  - `PredictionRequest(symbol: str, horizon: int = 7)`
  - `PredictionResponse(predicted_prices: list, confidence_score: float, signal: str, historical: list)`
- [ ] **`src/services/data_service.py`** – orchestrates fetcher + cache + feature engineering.
- [ ] **`src/services/prediction_service.py`** – loads models at startup, runs `model.predict()` on the most recent 60 days, generates confidence score (based on model's variance or Monte Carlo dropout), and determines signal (BUY/SELL/HOLD).
- [ ] **`src/api/routes/auth.py`** – `/register` and `/login` endpoints using `passlib` and `python-jose` for JWT.
- [ ] **`src/api/routes/predict.py`** – `POST /predict` – requires valid JWT, calls `prediction_service`.
- [ ] **`src/api/dependencies.py`** – `get_current_user` dependency.
- [ ] **Create `src/main.py`** – initialise FastAPI app, include routers, add CORS middleware.
- [ ] **`tests/integration/test_api.py`** – test the `/predict` endpoint with a mock token.
- [ ] **`git_commit`** with message: `"feat(api): FastAPI with JWT auth and prediction endpoint"`

---

### Phase 4: Frontend Dashboard (Streamlit)

**Agent Task:** Build an interactive UI that consumes the API.

- [ ] **`src/streamlit_app/dashboard.py`**:
  - **Sidebar**: Login form (stores JWT in `st.session_state`).
  - **Main area**:
    - Ticker search bar with autocomplete (use a static list of S&P 500 symbols).
    - "Predict" button → calls `POST /predict` with the JWT.
    - Display:
      - Historical price chart (Plotly) with the forecasted line overlaid.
      - Key metrics: Predicted price, Confidence %, Trading Signal (with colour‑coded badges).
      - Technical indicators overlay toggle (RSI, MACD).
  - **Watchlist**:
    - Save/delete tickers (requires a separate `/watchlist` endpoint – agent should implement this as part of the phase).
- [ ] Run `streamlit run src/streamlit_app/dashboard.py` locally and manually verify the flow.
- [ ] **`git_commit`** with message: `"feat(ui): Streamlit dashboard with auth, predictions, and watchlist"`

---

### Phase 5: Integration, Testing & Bugfixing

**Agent Task:** Run the full stack end‑to‑end and fix any errors.

- [ ] Start the FastAPI server: `uvicorn src.main:app --reload`.
- [ ] Start the Streamlit app in a separate terminal.
- [ ] Test the complete user journey:
  1. Register a new user.
  2. Log in.
  3. Search for `MSFT`.
  4. Request a 7‑day forecast.
  5. Verify that the chart updates and the signal is displayed.
- [ ] Run the test suite: `pytest tests/` – ensure >80% coverage.
- [ ] Fix any latent bugs (e.g., shape mismatches, missing error handling for unknown symbols).
- [ ] Add a global disclaimer in the Streamlit footer: *"⚠️ Not financial advice. For educational purposes only."*
- [ ] **`git_commit`** with message: `"test: end-to-end integration and bug fixes"`

---

### Phase 6: Containerisation & Deployment Preparation

**Agent Task:** Package the app for cloud deployment.

- [ ] **Create `Dockerfile`** (multi‑stage):
  ```dockerfile
  FROM python:3.11-slim as builder
  WORKDIR /app
  COPY requirements.txt .
  RUN pip install --no-cache-dir -r requirements.txt
  
  FROM builder as runner
  COPY . .
  ENV PYTHONPATH=/app/src
  EXPOSE 8000 8501
  CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
  ```
- [ ] **Create `docker-compose.yml`**:
  ```yaml
  version: '3.8'
  services:
    api:
      build: .
      ports:
        - "8000:8000"
      env_file: .env
    streamlit:
      build: .
      command: streamlit run src/streamlit_app/dashboard.py --server.port=8501 --server.address=0.0.0.0
      ports:
        - "8501:8501"
      env_file: .env
      depends_on:
        - api
    postgres:
      image: postgres:15
      environment:
        POSTGRES_USER: user
        POSTGRES_PASSWORD: pass
        POSTGRES_DB: stocksdb
      volumes:
        - postgres_data:/var/lib/postgresql/data
  volumes:
    postgres_data:
  ```
- [ ] **Update README.md** with:
  - Setup instructions (clone, `.env`, docker-compose up).
  - API documentation link (FastAPI auto‑generated `/docs`).
  - Explanation of the model architecture and data sources.
- [ ] **`git_commit`** with message: `"ops: Dockerise app and finalise README"`

---

## 4. Agent Guardrails & Error Recovery

| Rule | Action |
|------|--------|
| **API rate limits** | If the agent receives a 429 from yfinance or Polygon, it must `sleep(60)` and retry. If persistent, it logs the error and asks the user to upgrade the data plan. |
| **Model training timeout** | If training exceeds 20 minutes, interrupt, reduce `epochs` to 10, and train a simpler model (e.g., Linear Regression) as a fallback. |
| **Database connection failure** | Fall back to SQLite (`sqlite:///./stocks.db`) if PostgreSQL is unavailable. |
| **Failed test** | The agent must not commit. It must read the failing test output, edit the relevant code, and re‑run the test until it passes (max 3 attempts, then ask the user for help). |
| **Sensitive data** | The agent must scan all written files for hardcoded secrets before commit. If detected, replace with `os.getenv("VAR")` and update `.env.example`. |

---

## 5. Data Cost Optimisation Strategy (Built into Agent Logic)

The agent is instructed to implement a **cost‑aware data layer**:

- **Default:** `yfinance` for free daily data during development.
- **Configuration flag:** `USE_PREMIUM_DATA=false` – when set to `true`, the agent wraps the fetcher to call Polygon/Databento (the user provides keys).
- **Smart caching:** The agent implements a TTL cache so that repeated requests for the same symbol within 5 minutes do not hit the external API.
- **Batch fetching:** When training, the agent downloads 5 years of data in a single batch per symbol (rather than multiple calls).

---

## 6. Success Criteria for the Agent

The agent can mark the entire project as **COMPLETE** only when:

1. All 6 phases are checked off.
2. The containerised application runs successfully via `docker-compose up`.
3. The user can register, log in, and get a prediction for any S&P 500 stock within 3 seconds.
4. The prediction response includes a confidence score and a disclaimers.
5. The test suite passes with coverage >75%.

---

## 7. How to Start the Agent

**Human Operator:** Copy this plan into the agent's context window (or provide it as a system file). Then issue the following initial command:

> *"Read the full `CODING_AGENT_PLAN.md` file. You are now the autonomous coding agent. Begin with Phase 0 and proceed sequentially. Stop and ask me for clarification if you encounter an ambiguous architectural decision."*

The agent will then initialise the environment, write the code, execute commands, and build the entire application step by step.
