"""Safe local filesystem path resolution and storage directory initialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from backend.app.core.exceptions import StorageError

if TYPE_CHECKING:
    from backend.app.core.config import Settings


def get_project_root() -> Path:
    """Return the repository root resolved dynamically from this module's location."""
    return Path(__file__).resolve().parents[3]


def resolve_path(path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path cross-platform relative to base_dir without using hardcoded host paths."""
    raw = str(path)
    if "\x00" in raw:
        raise StorageError("Filesystem path contains an invalid null byte.")

    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        root = (base_dir or get_project_root()).resolve()
        candidate = root / candidate
    return candidate.resolve()


def ensure_within_directory(target: Path, parent: Path) -> Path:
    """Verify that target resolves strictly inside parent to prevent path traversal."""
    resolved_target = target.resolve()
    resolved_parent = parent.resolve()
    if not resolved_target.is_relative_to(resolved_parent):
        raise StorageError("Resolved path escapes its permitted root directory.")
    return resolved_target


@dataclass(frozen=True)
class StoragePaths:
    """Resolved local directory layout for datasets, media, models, indexes, and logs."""

    project_root: Path
    datasets_dir: Path
    datasets_raw_dir: Path
    datasets_processed_dir: Path
    datasets_benchmarks_dir: Path
    storage_dir: Path
    database_dir: Path
    database_file: Path
    images_dir: Path
    videos_dir: Path
    thumbnails_dir: Path
    models_dir: Path
    embeddings_dir: Path
    indexes_dir: Path
    experiments_dir: Path
    checkpoints_dir: Path
    logs_dir: Path

    def required_directories(self) -> tuple[Path, ...]:
        """Return all directories that must exist on disk for local operation."""
        return (
            self.datasets_dir,
            self.datasets_raw_dir,
            self.datasets_processed_dir,
            self.datasets_benchmarks_dir,
            self.storage_dir,
            self.database_dir,
            self.images_dir,
            self.videos_dir,
            self.thumbnails_dir,
            self.models_dir,
            self.embeddings_dir,
            self.indexes_dir,
            self.experiments_dir,
            self.checkpoints_dir,
            self.logs_dir,
        )

    def all_directories_exist(self) -> bool:
        """Return True if all required storage and dataset directories exist."""
        return all(directory.is_dir() for directory in self.required_directories())


def resolve_storage_paths(settings: Settings, base_dir: Path | None = None) -> StoragePaths:
    """Resolve all configured storage and dataset paths without modifying the filesystem."""
    root = (base_dir or get_project_root()).resolve()
    datasets_dir = resolve_path(settings.datasets_dir, root)
    storage_dir = resolve_path(settings.storage_dir, root)
    database_file = resolve_path(settings.database_path, root)

    return StoragePaths(
        project_root=root,
        datasets_dir=datasets_dir,
        datasets_raw_dir=datasets_dir / "raw",
        datasets_processed_dir=datasets_dir / "processed",
        datasets_benchmarks_dir=datasets_dir / "benchmarks",
        storage_dir=storage_dir,
        database_dir=database_file.parent,
        database_file=database_file,
        images_dir=resolve_path(settings.images_dir, root),
        videos_dir=resolve_path(settings.videos_dir, root),
        thumbnails_dir=resolve_path(settings.thumbnails_dir, root),
        models_dir=resolve_path(settings.models_dir, root),
        embeddings_dir=resolve_path(settings.embeddings_dir, root),
        indexes_dir=resolve_path(settings.indexes_dir, root),
        experiments_dir=resolve_path(settings.experiments_dir, root),
        checkpoints_dir=resolve_path(settings.checkpoints_dir, root),
        logs_dir=resolve_path(settings.logs_dir, root),
    )


def initialize_storage(settings: Settings, base_dir: Path | None = None) -> StoragePaths:
    """Create all local storage and dataset directories if they do not exist."""
    paths = resolve_storage_paths(settings, base_dir=base_dir)
    try:
        for directory in paths.required_directories():
            directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StorageError("Failed to initialize local storage directories.") from exc
    return paths
