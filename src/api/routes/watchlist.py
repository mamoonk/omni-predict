"""Watchlist API routes."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from src.api.dependencies import get_current_user
from src.api.schemas import WatchlistItemCreate, WatchlistItemResponse
from src.db.database import get_db
from src.db.models import User, WatchlistItem

router = APIRouter(prefix="/watchlist", tags=["watchlist"])


@router.get("", response_model=List[WatchlistItemResponse])
def list_watchlist(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[WatchlistItem]:
    return db.query(WatchlistItem).filter(WatchlistItem.user_id == current_user.id).all()


@router.post("", response_model=WatchlistItemResponse, status_code=status.HTTP_201_CREATED)
def add_to_watchlist(
    item: WatchlistItemCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WatchlistItem:
    symbol = item.symbol.upper()
    existing = (
        db.query(WatchlistItem)
        .filter(WatchlistItem.user_id == current_user.id, WatchlistItem.symbol == symbol)
        .first()
    )
    if existing:
        raise HTTPException(status_code=400, detail=f"{symbol} already in watchlist")

    watchlist_item = WatchlistItem(user_id=current_user.id, symbol=symbol)
    db.add(watchlist_item)
    db.commit()
    db.refresh(watchlist_item)
    return watchlist_item


@router.delete("/{symbol}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
def remove_from_watchlist(
    symbol: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    item = (
        db.query(WatchlistItem)
        .filter(
            WatchlistItem.user_id == current_user.id,
            WatchlistItem.symbol == symbol.upper(),
        )
        .first()
    )
    if not item:
        raise HTTPException(status_code=404, detail=f"{symbol.upper()} not in watchlist")
    db.delete(item)
    db.commit()
