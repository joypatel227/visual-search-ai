"""SQLite engine initialization, session lifecycle, and connectivity verification."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import Request
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.exceptions import DatabaseError


@dataclass(frozen=True)
class DatabaseStatus:
    """Connectivity and integrity pragma status for local SQLite."""

    connected: bool
    foreign_keys_enabled: bool


def _build_sqlite_url(database_path: Path | str) -> tuple[str, bool]:
    if isinstance(database_path, str) and database_path == ":memory:":
        return "sqlite:///:memory:", True
    resolved = Path(database_path).resolve()
    return f"sqlite:///{resolved.as_posix()}", False


def create_sqlite_engine(database_path: Path | str, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine for local SQLite with foreign key enforcement."""
    url, is_memory = _build_sqlite_url(database_path)
    if not is_memory:
        Path(database_path).resolve().parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        url,
        echo=echo,
        future=True,
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _configure_sqlite_connection(dbapi_connection: object, _record: object) -> None:
        cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
        try:
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("PRAGMA busy_timeout = 5000;")
            if not is_memory:
                cursor.execute("PRAGMA journal_mode = WAL;")
                cursor.execute("PRAGMA synchronous = NORMAL;")
        finally:
            cursor.close()

    return engine


class DatabaseManager:
    """Manages SQLite engine lifecycle, transactions, and health verification."""

    def __init__(self, database_path: Path | str, *, echo: bool = False) -> None:
        self.database_path = database_path
        self.engine: Engine = create_sqlite_engine(database_path, echo=echo)
        self.session_factory: sessionmaker[Session] = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Provide a transactional SQLAlchemy session with automatic rollback on error."""
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def verify_connectivity(self) -> DatabaseStatus:
        """Execute a lightweight query and verify SQLite foreign_keys enforcement."""
        try:
            with self.engine.connect() as connection:
                ping = connection.execute(text("SELECT 1")).scalar_one()
                fk_flag = connection.execute(text("PRAGMA foreign_keys")).scalar_one()
            return DatabaseStatus(
                connected=(ping == 1),
                foreign_keys_enabled=(int(fk_flag) == 1),
            )
        except SQLAlchemyError as exc:
            raise DatabaseError("SQLite connectivity check failed.") from exc

    def dispose(self) -> None:
        """Close pooled connections and dispose the underlying SQLAlchemy engine."""
        self.engine.dispose()


def get_db_session(request: Request) -> Iterator[Session]:
    """FastAPI dependency yielding a managed database session per request."""
    db: DatabaseManager | None = getattr(request.app.state, "db", None)
    if db is None:
        raise DatabaseError("Database manager is not initialized.")

    session = db.session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
