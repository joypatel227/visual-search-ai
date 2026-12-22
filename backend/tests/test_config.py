"""Tests for typed Pydantic Settings configuration and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.core.config import Settings


def test_default_settings_bind_locally() -> None:
    """Default configuration binds strictly to 127.0.0.1 and localhost:3000."""
    settings = Settings(_env_file=None)
    assert settings.app_name == "visual-search-ai"
    assert settings.app_version == "0.1.0"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.is_local_bind is True
    assert settings.frontend_origin == "http://localhost:3000"
    assert "http://localhost:3000" in settings.cors_origins
    assert "http://127.0.0.1:3000" in settings.cors_origins
    assert settings.random_seed == 42
    assert settings.offline_mode is False
    assert settings.device_preference == "auto"


def test_settings_normalizes_enums_and_rebases_storage(tmp_path: Path) -> None:
    """Custom storage_dir rebases unset subpaths and normalizes string case."""
    custom_storage = tmp_path / "custom_storage"
    settings = Settings(
        _env_file=None,
        environment="DEVELOPMENT",
        log_level="debug",
        device_preference="CUDA",
        storage_dir=custom_storage,
        frontend_origin="http://localhost:3000/",
    )
    assert settings.environment == "development"
    assert settings.log_level == "DEBUG"
    assert settings.device_preference == "cuda"
    assert settings.frontend_origin == "http://localhost:3000"
    assert settings.database_path == custom_storage / "database" / "visual_search.db"
    assert settings.images_dir == custom_storage / "images"
    assert settings.models_dir == custom_storage / "models"
    assert settings.indexes_dir == custom_storage / "indexes"
    assert settings.logs_dir == custom_storage / "logs"


def test_settings_preserves_explicit_database_override(tmp_path: Path) -> None:
    """Explicit database_path is preserved even when storage_dir is customized."""
    explicit_db = tmp_path / "override.sqlite"
    settings = Settings(
        _env_file=None,
        storage_dir=tmp_path / "storage",
        database_path=explicit_db,
    )
    assert settings.database_path == explicit_db
    assert settings.images_dir == tmp_path / "storage" / "images"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"port": 0},
        {"port": 70000},
        {"random_seed": -1},
        {"log_level": "TRACE"},
        {"device_preference": "tpu"},
        {"environment": "staging"},
        {"frontend_origin": "ftp://localhost:3000"},
        {"app_name": "   "},
        {"host": ""},
    ],
)
def test_invalid_settings_raise_validation_error(kwargs: dict[str, object]) -> None:
    """Invalid configuration values are rejected by Pydantic validation."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)
