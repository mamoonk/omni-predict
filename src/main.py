"""FastAPI application entry point."""

from __future__ import annotations

import os

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import auth, indicators, predict, watchlist
from src.db.database import init_db

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Stocks & Futures Predictor API",
    description="ML-powered stock price prediction with JWT authentication",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(indicators.router)
app.include_router(predict.router)
app.include_router(watchlist.router)


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok"}
