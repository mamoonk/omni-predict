"""Database configuration with PostgreSQL primary and SQLite fallback."""

from __future__ import annotations

import os

from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

from src.utils.logger import get_logger

logger = get_logger(__name__)

Base = declarative_base()


def get_database_url() -> str:
    """Return database URL, falling back to SQLite if Postgres unavailable."""
    url = os.getenv("DATABASE_URL", "sqlite:///./stocks.db")
    if url.startswith("postgresql"):
        try:
            engine = create_engine(url, pool_pre_ping=True)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Using PostgreSQL database")
            return url
        except Exception as exc:
            logger.warning("PostgreSQL unavailable (%s); falling back to SQLite", exc)
    return "sqlite:///./stocks.db"


DATABASE_URL = get_database_url()
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    """Yield a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all database tables."""
    from src.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
