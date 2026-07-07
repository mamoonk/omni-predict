"""Pydantic schemas for API request/response models."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class UserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=6)


class UserLogin(BaseModel):
    username: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class TokenData(BaseModel):
    username: Optional[str] = None


class PredictionRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)
    horizon: int = Field(default=7, ge=1, le=30)


class HistoricalPoint(BaseModel):
    date: str
    close: float


class PredictionResponse(BaseModel):
    symbol: str
    predicted_prices: List[float]
    confidence_score: float
    signal: str
    historical: List[HistoricalPoint]
    disclaimer: str = "Not financial advice. For educational purposes only."


class WatchlistItemCreate(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)


class WatchlistItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    symbol: str
