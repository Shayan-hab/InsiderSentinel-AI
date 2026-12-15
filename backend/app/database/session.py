"""SQLAlchemy engine/session with SQLite fallback for local demos."""

from __future__ import annotations

import logging
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def _build_engine():
    settings = get_settings()
    if settings.use_memory_store or settings.app_env == "development":
        # Prefer SQLite for zero-dependency local demos; Postgres used in Docker Compose
        url = "sqlite:///./insider_sentinel.db"
        engine = create_engine(url, connect_args={"check_same_thread": False})
        logger.info("Using SQLite database for local/demo mode")
        return engine
    try:
        engine = create_engine(settings.sqlalchemy_url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        logger.info("Connected to PostgreSQL")
        return engine
    except Exception as exc:  # noqa: BLE001
        logger.warning("PostgreSQL unavailable (%s); falling back to SQLite", exc)
        return create_engine("sqlite:///./insider_sentinel.db", connect_args={"check_same_thread": False})


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from backend.app.models import entities  # noqa: F401

    Base.metadata.create_all(bind=engine)
