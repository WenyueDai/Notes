from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


def default_db_path() -> str:
    path = os.environ.get("HRH_DB_PATH", "./data/hrh.db")
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return path


def make_engine(db_path: str | None = None, *, echo: bool = False) -> Engine:
    """Local-first storage (spec section 34): a plain SQLite file, no external services."""
    path = db_path or default_db_path()
    url = "sqlite:///:memory:" if path == ":memory:" else f"sqlite:///{path}"
    return create_engine(url, echo=echo, connect_args={"check_same_thread": False})


def make_session_factory(engine: Engine) -> sessionmaker:
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    from app.database import orm  # noqa: F401  registers ORM models on Base

    Base.metadata.create_all(engine)
