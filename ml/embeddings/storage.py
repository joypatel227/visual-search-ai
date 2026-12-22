"""Atomic NumPy .npy embedding persistence and integrity verification."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np

from ml.embeddings.math import EmbeddingMathError, validate_embedding_array


class EmbeddingStorageError(RuntimeError):
    """Raised when reading, writing, or validating persisted .npy embedding files fails."""


def compute_embedding_checksum(vector: np.ndarray) -> str:
    """Compute SHA-256 checksum over canonical little-endian Float32 vector bytes."""
    arr = validate_embedding_array(vector, allow_batch=False)
    canonical = np.ascontiguousarray(arr, dtype="<f4")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def save_embedding_npy(destination: Path, vector: Any) -> str:
    """Atomically write a validated 1D Float32 vector to .npy and return its checksum."""
    arr = validate_embedding_array(vector, allow_batch=False, require_finite=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(f".tmp_{destination.stem}_{os.getpid()}.npy")

    try:
        with temp_path.open("wb") as handle:
            np.save(handle, arr, allow_pickle=False)
        os.replace(temp_path, destination)
        return compute_embedding_checksum(arr)
    except (OSError, ValueError, EmbeddingMathError) as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise EmbeddingStorageError("Failed to persist embedding vector cleanly.") from exc


def load_embedding_npy(
    source: Path,
    *,
    expected_dim: int | None = None,
    expected_checksum: str | None = None,
) -> np.ndarray:
    """Load a persisted Float32 .npy vector safely with allow_pickle=False."""
    if not source.is_file():
        raise EmbeddingStorageError("Embedding vector file does not exist.")

    try:
        loaded = np.load(source, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise EmbeddingStorageError("Embedding vector file could not be read.") from exc

    if loaded.dtype != np.float32:
        raise EmbeddingStorageError(
            f"Invalid stored embedding dtype '{loaded.dtype}'; expected float32."
        )

    try:
        arr = validate_embedding_array(
            loaded,
            expected_dim=expected_dim,
            allow_batch=False,
            require_finite=True,
        )
    except EmbeddingMathError as exc:
        raise EmbeddingStorageError(str(exc)) from exc

    if expected_checksum is not None:
        actual = compute_embedding_checksum(arr)
        if actual != expected_checksum:
            raise EmbeddingStorageError("Persisted embedding failed SHA-256 checksum verification.")

    return arr
