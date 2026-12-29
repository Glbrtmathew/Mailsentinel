"""FastAPI database session management."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from src.data.db import check_db_connection, get_engine, get_session_factory

_engine: Engine | None = None
_SessionLocal = None
_active_url: str | None = None


def reset_db_engine(database_url: str | None = None) -> Engine:
    """Dispose existing SQLAlchemy engine and bind a new DATABASE_URL at runtime."""
    global _engine, _SessionLocal, _active_url
    if _engine is not None:
        _engine.dispose()
    _active_url = database_url
    _engine = get_engine(database_url)
    _SessionLocal = get_session_factory(_engine)
    return _engine


def get_db_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = get_engine(_active_url)
    return _engine


def is_db_available() -> bool:
    return check_db_connection(get_db_engine())


def get_db() -> Generator[Session, None, None]:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = get_session_factory(get_db_engine())
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()
