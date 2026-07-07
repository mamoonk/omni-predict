"""Technical indicators API route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import get_current_user
from src.db.models import User
from src.services.data_service import DataService

router = APIRouter(prefix="/indicators", tags=["indicators"])
data_service = DataService()


@router.get("/{symbol}")
def get_indicators(
    symbol: str,
    current_user: User = Depends(get_current_user),
) -> dict:
    try:
        df = data_service.get_indicators(symbol.upper(), days=365)
        tail = df.tail(90)
        data = []
        for idx, row in tail.iterrows():
            data.append({
                "date": idx.strftime("%Y-%m-%d"),
                "RSI": round(float(row.get("RSI", 0)), 2),
                "MACD": round(float(row.get("MACD", 0)), 4),
                "MACD_signal": round(float(row.get("MACD_signal", 0)), 4),
                "SMA_20": round(float(row.get("SMA_20", 0)), 2),
                "EMA_20": round(float(row.get("EMA_20", 0)), 2),
                "BB_upper": round(float(row.get("BB_upper", 0)), 2),
                "BB_lower": round(float(row.get("BB_lower", 0)), 2),
            })
        return {"symbol": symbol.upper(), "data": data}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
