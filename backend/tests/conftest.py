"""Shared pytest fixtures for isolated Phase 01 and Phase 02 backend testing."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.main import create_app


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    """Return Settings scoped strictly to a temporary directory per test."""
    return Settings(
        _env_file=None,
        environment="test",
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
        log_level="WARNING",
        device_preference="cpu",
    )


@pytest.fixture()
def api_client(isolated_settings: Settings) -> Iterator[TestClient]:
    """Provide a TestClient running full FastAPI lifespan inside temp storage."""
    application = create_app(isolated_settings)
    with TestClient(application) as client:
        Base.metadata.create_all(application.state.db.engine)
        yield client
