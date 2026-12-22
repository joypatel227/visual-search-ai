"""Tests for cross-platform local storage path resolution and initialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.core.config import Settings
from backend.app.core.exceptions import StorageError
from backend.app.core.storage import (
    ensure_within_directory,
    get_project_root,
    initialize_storage,
    resolve_path,
)


def test_project_root_resolves_dynamically() -> None:
    """Project root resolves to the repository directory containing pyproject.toml."""
    root = get_project_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "backend" / "app" / "main.py").is_file()


def test_initialize_storage_creates_all_required_directories(tmp_path: Path) -> None:
    """Storage initialization creates all dataset and storage subdirectories."""
    settings = Settings(
        _env_file=None,
        datasets_dir=tmp_path / "datasets",
        storage_dir=tmp_path / "storage",
    )
    paths = initialize_storage(settings, base_dir=tmp_path)

    assert paths.all_directories_exist() is True
    for expected in (
        paths.datasets_raw_dir,
        paths.datasets_processed_dir,
        paths.datasets_benchmarks_dir,
        paths.database_dir,
        paths.images_dir,
        paths.videos_dir,
        paths.thumbnails_dir,
        paths.models_dir,
        paths.embeddings_dir,
        paths.indexes_dir,
        paths.experiments_dir,
        paths.logs_dir,
    ):
        assert expected.is_dir()

    # Verify idempotent re-execution
    second = initialize_storage(settings, base_dir=tmp_path)
    assert second == paths


def test_resolve_path_rejects_null_bytes(tmp_path: Path) -> None:
    """Path resolution rejects strings containing null bytes."""
    with pytest.raises(StorageError):
        resolve_path("bad\x00path", base_dir=tmp_path)


def test_ensure_within_directory_blocks_traversal(tmp_path: Path) -> None:
    """Path containment helper rejects paths escaping the permitted root."""
    root = tmp_path / "storage"
    root.mkdir()
    safe_child = root / "images" / "sample.jpg"
    assert ensure_within_directory(safe_child, root) == safe_child.resolve()

    outside = tmp_path / "secret.txt"
    with pytest.raises(StorageError):
        ensure_within_directory(outside, root)
