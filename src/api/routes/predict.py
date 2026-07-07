"""Prediction API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import get_current_user
from src.api.schemas import PredictionRequest, PredictionResponse
from src.db.models import User
from src.services.prediction_service import PredictionService

router = APIRouter(prefix="/predict", tags=["predict"])
prediction_service = PredictionService()


@router.post("", response_model=PredictionResponse)
def predict(
    request: PredictionRequest,
    current_user: User = Depends(get_current_user),
) -> PredictionResponse:
    try:
        result = prediction_service.predict(request.symbol, request.horizon)
        return PredictionResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Model not trained for {request.symbol.upper()}. Run training first.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
