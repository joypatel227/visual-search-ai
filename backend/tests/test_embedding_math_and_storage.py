"""Unit tests for embedding mathematics, validation, and atomic .npy storage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.embeddings import (
    EmbeddingMathError,
    EmbeddingStorageError,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    l2_norm,
    l2_normalize,
    load_embedding_npy,
    pairwise_cosine_similarity,
    save_embedding_npy,
    validate_embedding_array,
)


def test_l2_normalize_dot_cosine_pairwise_and_euclidean() -> None:
    """Normalized embeddings yield unit norms, matching dot/cosine, and exact distances."""
    a = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 4.0, 3.0], dtype=np.float32)

    norm_a = l2_normalize(a)
    norm_b = l2_normalize(b)
    assert np.isclose(l2_norm(norm_a), 1.0, atol=1e-6)
    assert np.isclose(l2_norm(norm_b), 1.0, atol=1e-6)

    expected_cos = 16.0 / 25.0
    assert np.isclose(cosine_similarity(a, b), expected_cos, atol=1e-6)
    assert np.isclose(dot_product(norm_a, norm_b), cosine_similarity(norm_a, norm_b), atol=1e-6)
    assert np.isclose(euclidean_distance(a, b), np.sqrt(18.0), atol=1e-5)

    sim_matrix = pairwise_cosine_similarity(np.stack([a, b]), np.stack([a, b]))
    assert sim_matrix.shape == (2, 2)
    assert sim_matrix.dtype == np.float32
    assert np.isclose(sim_matrix[0, 0], 1.0, atol=1e-6)
    assert np.isclose(sim_matrix[0, 1], expected_cos, atol=1e-6)


@pytest.mark.parametrize(
    "bad_input",
    [
        np.array([], dtype=np.float32),
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        np.array([1.0, np.nan, 0.0], dtype=np.float32),
        np.array([1.0, np.inf, 0.0], dtype=np.float32),
        np.array([True, False, True]),
        np.array(["a", "b"]),
        "not-an-array",
    ],
)
def test_math_rejects_zero_norm_nan_inf_empty_and_invalid_types(bad_input: object) -> None:
    """Zero-norm, empty, non-finite, boolean, string, and non-array inputs fail explicitly."""
    with pytest.raises(EmbeddingMathError):
        l2_normalize(bad_input)


def test_dimension_mismatch_raises_embedding_math_error() -> None:
    """Mismatched vector dimensions are rejected cleanly."""
    v1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    v2 = np.array([1.0, 2.0], dtype=np.float32)
    with pytest.raises(EmbeddingMathError):
        cosine_similarity(v1, v2)
    with pytest.raises(EmbeddingMathError):
        dot_product(v1, v2)
    with pytest.raises(EmbeddingMathError):
        euclidean_distance(v1, v2)
    with pytest.raises(EmbeddingMathError):
        validate_embedding_array(v1, expected_dim=512)


def test_npy_save_load_checksum_and_tamper_detection(tmp_path: Path) -> None:
    """Embeddings serialize atomically as Float32 .npy and verify SHA-256 checksums."""
    vec = l2_normalize(np.arange(1, 513, dtype=np.float32))
    out_file = tmp_path / "model_1" / "asset_1.npy"
    checksum = save_embedding_npy(out_file, vec)
    assert out_file.is_file()

    loaded = load_embedding_npy(out_file, expected_dim=512, expected_checksum=checksum)
    assert loaded.dtype == np.float32
    assert loaded.shape == (512,)
    assert np.allclose(loaded, vec, atol=1e-7)

    # Checksum mismatch detection
    with pytest.raises(EmbeddingStorageError):
        load_embedding_npy(out_file, expected_dim=512, expected_checksum="0" * 64)

    # Wrong dimension detection
    with pytest.raises(EmbeddingStorageError):
        load_embedding_npy(out_file, expected_dim=768, expected_checksum=checksum)

    # Wrong dtype rejection
    f64_file = tmp_path / "f64.npy"
    np.save(f64_file, vec.astype(np.float64), allow_pickle=False)
    with pytest.raises(EmbeddingStorageError):
        load_embedding_npy(f64_file)
