"""Tests for local SQLite connectivity, foreign keys, and transaction safety."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import ForeignKey, Integer, String
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.app.core.exceptions import DatabaseError
from backend.app.database.session import DatabaseManager


class _TempBase(DeclarativeBase):
    pass


class _ParentItem(_TempBase):
    __tablename__ = "temp_parent"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64))


class _ChildItem(_TempBase):
    __tablename__ = "temp_child"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    parent_id: Mapped[int] = mapped_column(
        ForeignKey("temp_parent.id", ondelete="CASCADE"),
    )


def test_database_connectivity_and_foreign_key_enforcement(tmp_path: Path) -> None:
    """SQLite engine connects cleanly and enforces PRAGMA foreign_keys = ON."""
    db_file = tmp_path / "db" / "test.db"
    db = DatabaseManager(db_file)
    try:
        status = db.verify_connectivity()
        assert status.connected is True
        assert status.foreign_keys_enabled is True
        assert db_file.is_file()

        _TempBase.metadata.create_all(db.engine)
        with pytest.raises(IntegrityError), db.session_scope() as session:
            session.add(_ChildItem(parent_id=9999))
    finally:
        db.dispose()


def test_session_scope_commits_and_rolls_back_on_error(tmp_path: Path) -> None:
    """session_scope commits successful work and rolls back failing transactions."""
    db = DatabaseManager(tmp_path / "txn.db")
    try:
        _TempBase.metadata.create_all(db.engine)

        with db.session_scope() as session:
            session.add(_ParentItem(id=1, name="committed"))

        with pytest.raises(RuntimeError), db.session_scope() as session:
            session.add(_ParentItem(id=2, name="rolled_back"))
            raise RuntimeError("Simulated failure")

        with db.session_scope() as session:
            rows = session.query(_ParentItem).all()
            assert [row.name for row in rows] == ["committed"]
    finally:
        db.dispose()


def test_verify_connectivity_raises_database_error_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connectivity failures surface as structured DatabaseError exceptions."""
    db = DatabaseManager(tmp_path / "fail.db")
    try:

        def _broken_connect() -> object:
            from sqlalchemy.exc import OperationalError

            raise OperationalError("SELECT 1", {}, Exception("disk error"))

        monkeypatch.setattr(db.engine, "connect", _broken_connect)
        with pytest.raises(DatabaseError):
            db.verify_connectivity()
    finally:
        db.dispose()
