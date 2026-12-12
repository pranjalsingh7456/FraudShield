from __future__ import annotations

import os
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


def database_required() -> bool:
    return os.getenv("REQUIRE_DATABASE", "false").lower() == "true"


@lru_cache(maxsize=1)
def get_engine():
    url = os.getenv("DATABASE_URL")

    if not url:
        raise RuntimeError("DATABASE_URL is not configured.")

    return create_engine(
        url,
        pool_pre_ping=True,
        future=True,
        connect_args={"connect_timeout": 3},
    )


@lru_cache(maxsize=1)
def get_session_factory():
    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        autocommit=False,
    )


def get_db():
    """
    Provide a database session only when the application
    is configured to use the database.
    """
    if not database_required():
        yield None
        return

    session = get_session_factory()()

    try:
        yield session
    finally:
        session.close()


def check_connection() -> bool:
    if not os.getenv("DATABASE_URL"):
        return False

    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False