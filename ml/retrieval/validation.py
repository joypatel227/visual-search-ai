"""Strict vector and vector-ID validation before indexing or search."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.core.exceptions import ValidationAppError
from ml.embeddings.math import EmbeddingMathError, validate_embedding_array


def compute_file_sha256(file_path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a serialized index or manifest file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_vectors_for_index(
    vectors: Any,
    *,
    expected_dim: int,
    allow_batch: bool = True,
    norm_tol: float = 1e-3,
) -> np.ndarray:
    """Validate Float32 contiguous finite vectors and enforce L2-normalization.

    Never silently re-normalizes unnormalized or corrupted vectors.
    """
    try:
        arr = validate_embedding_array(
            vectors,
            expected_dim=expected_dim,
            allow_batch=allow_batch,
            require_finite=True,
            require_non_zero=True,
        )
    except EmbeddingMathError as exc:
        raise ValidationAppError(str(exc), error_code="invalid_index_vector") from exc

    norms = np.linalg.norm(arr, axis=-1)
    if np.any(np.abs(norms - 1.0) > norm_tol):
        raise ValidationAppError(
            "Vector failed L2-normalization integrity check; vectors must already be unit-norm.",
            error_code="unnormalized_vector",
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def validate_vector_ids(vector_ids: Any) -> np.ndarray:
    """Validate non-empty 1D positive signed int64 vector IDs with no duplicates."""
    if not isinstance(vector_ids, (np.ndarray, list, tuple)):
        raise ValidationAppError("vector_ids must be a sequence or NumPy array.")
    arr = np.asarray(vector_ids)
    if arr.ndim != 1 or arr.size == 0:
        raise ValidationAppError("vector_ids must be a non-empty 1D array.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValidationAppError(f"vector_ids must have integer dtype, got '{arr.dtype}'.")

    ids = np.ascontiguousarray(arr, dtype=np.int64)
    if np.any(ids <= 0):
        raise ValidationAppError(
            "All vector_ids must be positive signed 64-bit integers (>= 1).",
            error_code="invalid_vector_id",
        )
    if np.unique(ids).size != ids.size:
        raise ValidationAppError(
            "Duplicate vector_ids found in batch.",
            error_code="duplicate_vector_id",
        )
    return ids
