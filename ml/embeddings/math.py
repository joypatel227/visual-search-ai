"""Validated Float32 embedding mathematics and similarity operations."""

from __future__ import annotations

from typing import Any

import numpy as np


class EmbeddingMathError(ValueError):
    """Raised when embedding vectors fail shape, type, finiteness, or norm checks."""


def validate_embedding_array(
    array: Any,
    *,
    expected_dim: int | None = None,
    allow_batch: bool = False,
    require_finite: bool = True,
    require_non_zero: bool = False,
    eps: float = 1e-12,
) -> np.ndarray:
    """Validate numeric embedding vector or 2D batch and convert to contiguous Float32."""
    if not isinstance(array, (np.ndarray, list, tuple)):
        raise EmbeddingMathError("Embedding input must be a NumPy array or numeric sequence.")

    arr = np.asarray(array)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise EmbeddingMathError(f"Embedding dtype must be real numeric, got '{arr.dtype}'.")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise EmbeddingMathError("Complex-valued embeddings are not supported.")

    if arr.ndim == 1 or (arr.ndim == 2 and allow_batch):
        pass
    else:
        expected_dims = "1D or 2D" if allow_batch else "1D"
        raise EmbeddingMathError(f"Expected {expected_dims} embedding array, got {arr.ndim}D.")

    if arr.size == 0 or arr.shape[0] == 0 or arr.shape[-1] == 0:
        raise EmbeddingMathError("Embedding array must not be empty or zero-length.")

    if expected_dim is not None and arr.shape[-1] != expected_dim:
        raise EmbeddingMathError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {arr.shape[-1]}."
        )

    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if require_finite and not np.all(np.isfinite(f32)):
        raise EmbeddingMathError("Embedding array contains NaN or infinite values.")

    if require_non_zero:
        norms = np.linalg.norm(f32, axis=-1)
        if np.any(norms <= eps):
            raise EmbeddingMathError("Embedding contains a zero-norm vector.")

    return f32


def l2_norm(vector_or_batch: Any) -> float | np.ndarray:
    """Compute the L2 norm of a 1D vector (float) or 2D batch (1D Float32 array)."""
    arr = validate_embedding_array(vector_or_batch, allow_batch=True)
    if arr.ndim == 1:
        return float(np.linalg.norm(arr))
    return np.linalg.norm(arr, axis=-1).astype(np.float32)


def l2_normalize(vector_or_batch: Any, *, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D vector or 2D batch, rejecting zero-norm vectors explicitly."""
    arr = validate_embedding_array(
        vector_or_batch,
        allow_batch=True,
        require_finite=True,
        require_non_zero=True,
        eps=eps,
    )
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return np.ascontiguousarray(arr / norm, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def dot_product(vec_a: Any, vec_b: Any) -> float:
    """Compute dot product between two equal-dimensional 1D embeddings."""
    a = validate_embedding_array(vec_a, allow_batch=False)
    b = validate_embedding_array(vec_b, expected_dim=a.shape[0], allow_batch=False)
    return float(np.dot(a, b))


def cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    """Compute cosine similarity in [-1, 1] between two non-zero 1D embeddings.

    Note: Cosine similarity is an uncalibrated geometric angle score, not a probability.
    """
    a = l2_normalize(validate_embedding_array(vec_a, allow_batch=False))
    b = l2_normalize(validate_embedding_array(vec_b, expected_dim=a.shape[0], allow_batch=False))
    score = float(np.dot(a, b))
    return max(-1.0, min(1.0, score))


def pairwise_cosine_similarity(queries: Any, gallery: Any) -> np.ndarray:
    """Compute an [M, N] cosine similarity matrix between 2D normalized batches."""
    q = validate_embedding_array(queries, allow_batch=True)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    g = validate_embedding_array(gallery, expected_dim=q.shape[1], allow_batch=True)
    if g.ndim == 1:
        g = g.reshape(1, -1)

    q_norm = l2_normalize(q)
    g_norm = l2_normalize(g)
    sim = np.matmul(q_norm, g_norm.T).astype(np.float32)
    return np.clip(sim, -1.0, 1.0)


def euclidean_distance(vec_a: Any, vec_b: Any) -> float:
    """Compute Euclidean (L2) distance between two equal-dimensional 1D embeddings."""
    a = validate_embedding_array(vec_a, allow_batch=False)
    b = validate_embedding_array(vec_b, expected_dim=a.shape[0], allow_batch=False)
    return float(np.linalg.norm(a - b))
