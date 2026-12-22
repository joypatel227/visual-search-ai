"""Structural verification tests for the visual-search-ai repository layout."""

from __future__ import annotations

from backend.app.core.storage import get_project_root


def test_required_repository_structure_exists() -> None:
    """All top-level directories, ML subpackages, and root configs are present."""
    root = get_project_root()

    required_dirs = [
        "backend/app/core",
        "backend/app/database",
        "backend/app/modules",
        "backend/app/schemas",
        "backend/tests",
        "frontend",
        "ml/encoders",
        "ml/preprocessing",
        "ml/embeddings",
        "ml/detection",
        "ml/retrieval",
        "ml/reranking",
        "ml/training",
        "ml/evaluation",
        "pipelines/ingestion",
        "pipelines/indexing",
        "pipelines/video",
        "datasets/raw",
        "datasets/processed",
        "datasets/benchmarks",
        "storage/database",
        "storage/images",
        "storage/videos",
        "storage/thumbnails",
        "storage/models",
        "storage/embeddings",
        "storage/indexes",
        "storage/experiments",
        "storage/logs",
        "notebooks",
        "scripts",
        "configs",
        "tests",
        "docs",
    ]
    for relative_dir in required_dirs:
        assert (root / relative_dir).is_dir(), f"Missing directory: {relative_dir}"

    required_files = [
        "pyproject.toml",
        ".gitignore",
        ".env.example",
        "README.md",
        "docs/ARCHITECTURE.md",
        "docs/DEVELOPMENT_ROADMAP.md",
        "docs/ENVIRONMENT_SETUP.md",
        "docs/ENGINEERING_JOURNAL.md",
        "docs/DECISIONS.md",
    ]
    for relative_file in required_files:
        assert (root / relative_file).is_file(), f"Missing file: {relative_file}"
