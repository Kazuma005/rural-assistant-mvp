"""
database/db.py

SQLAlchemy engine/session setup for the local SQLite database that backs
persistent user profiles, applications, tasks, and notifications
(Milestone 3: Agentic state + persistence).

The database is a single local file (`rural_assistant.db`, resolved
relative to the project root so it works regardless of the current working
directory `streamlit run` is invoked from) - no external database server is
required, keeping this a fully local, offline-friendly demo.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "rural_assistant.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"

# `check_same_thread=False` is required because Streamlit may access the
# SQLite connection from more than one thread across reruns/widgets.
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

Base = declarative_base()


def init_db() -> None:
    """
    Create all tables if they don't already exist. Safe to call on every
    app startup - it's a no-op if the schema is already in place.
    """
    # Imported here (rather than at module level) so that all model classes
    # are registered on `Base.metadata` before `create_all` runs, without
    # creating a circular import between database.db and database.models.
    from database import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


@contextmanager
def get_session() -> Iterator[Session]:
    """
    Context manager yielding a SQLAlchemy session, committing on success,
    rolling back on error, and always closing the session afterward.

    Usage:
        with get_session() as session:
            session.add(some_row)
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
