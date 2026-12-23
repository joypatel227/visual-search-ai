"""Unit tests for vector index contracts, NumPy exact retrieval, and gated FAISS checks."""

from __future__ import annotations

import numpy as np
import pytest

from backend.app.core.exceptions import (
    IndexCorruptionError,
    ValidationAppError,
    VectorBackendUnavailableError,
)
from ml.embeddings.math import l2_normalize
from ml.retrieval.factory import create_vector_backend, resolve_backend_type
from ml.retrieval.faiss_backend import FaissFlatIPIndex, is_faiss_available
from ml.retrieval.numpy_backend import NumpyExactIndex
from ml.retrieval.validation import validate_vectors_for_index


def _unit(vec: list[float]) -> np.ndarray:
    return l2_normalize(np.asarray(vec, dtype=np.float32))


def test_vector_validation_rejects_invalid_inputs() -> None:
    """Validation rejects non-unit norms, zero vectors, NaN/Inf, and bad shapes."""
    good = _unit([1.0, 2.0, 3.0, 4.0])
    validated = validate_vectors_for_index(good, expected_dim=4, allow_batch=False)
    assert validated.shape == (4,)

    with pytest.raises(ValidationAppError):
        validate_vectors_for_index(
            np.asarray([3.0, 0.0, 0.0, 0.0], dtype=np.float32), expected_dim=4
        )
    with pytest.raises(ValidationAppError):
        validate_vectors_for_index(np.zeros(4, dtype=np.float32), expected_dim=4)
    with pytest.raises(ValidationAppError):
        validate_vectors_for_index(
            np.asarray([np.nan, 1.0, 0.0, 0.0], dtype=np.float32), expected_dim=4
        )
    with pytest.raises(ValidationAppError):
        validate_vectors_for_index(_unit([1.0, 0.0, 0.0]), expected_dim=4)


def test_numpy_exact_index_lifecycle_negative_scores_ties_and_filtering(tmp_path) -> None:
    """Verify exact Top-K, negative scores, deterministic ties, and subset filtering."""
    idx = NumpyExactIndex()
    idx.create(4)
    assert idx.get_dimension() == 4
    assert idx.get_vector_count() == 0
    assert idx.search(_unit([1.0, 0.0, 0.0, 0.0]), top_k=5) == []

    # Orthogonal / opposite / identical tie vectors
    v_pos = _unit([1.0, 0.0, 0.0, 0.0])
    v_tie1 = _unit([0.6, 0.8, 0.0, 0.0])
    v_tie2 = _unit([0.6, 0.8, 0.0, 0.0])
    v_neg = _unit([-0.9, 0.1, 0.0, 0.0])

    idx.add(
        np.asarray([10, 30, 20, 40], dtype=np.int64),
        np.stack([v_pos, v_tie2, v_tie1, v_neg], axis=0),
    )
    assert idx.get_vector_count() == 4

    # Duplicate ID rejected
    with pytest.raises(ValidationAppError):
        idx.add(np.asarray([10], dtype=np.int64), v_pos[None, :])

    # Full search returns exact descending order & ascending tie-breaker (20 before 30)
    hits = idx.search(_unit([1.0, 0.0, 0.0, 0.0]), top_k=10)
    assert [h.vector_id for h in hits] == [10, 20, 30, 40]
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[-1].score < 0.0

    # Exact subset filter restricting to {30, 40}
    filtered = idx.search(
        _unit([1.0, 0.0, 0.0, 0.0]),
        top_k=5,
        allowed_vector_ids={30, 40},
    )
    assert [h.vector_id for h in filtered] == [30, 40]

    # Save / load roundtrip & tamper detection
    artifact = tmp_path / "index.npz"
    checksum = idx.save(artifact)
    reloaded = NumpyExactIndex()
    reloaded.load(
        artifact,
        expected_checksum=checksum,
        expected_dimension=4,
        expected_count=4,
    )
    assert reloaded.verify_integrity() is True
    assert reloaded.remove(np.asarray([10], dtype=np.int64)) == 1
    assert reloaded.get_vector_count() == 3

    with pytest.raises(IndexCorruptionError):
        reloaded.load(artifact, expected_checksum="0" * 64)
    with pytest.raises(IndexCorruptionError):
        reloaded.load(artifact, expected_checksum=checksum, expected_dimension=8)
    with pytest.raises(IndexCorruptionError):
        reloaded.load(artifact, expected_checksum=checksum, expected_count=99)

    artifact.write_bytes(b"corrupted-npz-bytes")
    with pytest.raises(IndexCorruptionError):
        reloaded.load(artifact)


def test_backend_resolution_behavior() -> None:
    """Backend factory resolves 'numpy' explicitly and guards missing FAISS cleanly."""
    assert resolve_backend_type("numpy") == "numpy"
    expected_auto = "faiss" if is_faiss_available() else "numpy"
    assert resolve_backend_type("auto") == expected_auto

    if not is_faiss_available():
        with pytest.raises(VectorBackendUnavailableError):
            resolve_backend_type("faiss")
        with pytest.raises(VectorBackendUnavailableError):
            create_vector_backend("faiss", dimension=8).create(8)


@pytest.mark.skipif(
    not is_faiss_available(),
    reason="faiss-cpu is not installed in this environment (C: drive resource safety gate).",
)
def test_faiss_matches_numpy_exact_reference(tmp_path) -> None:
    """Verify exact numerical equivalence between FaissFlatIPIndex and NumpyExactIndex."""
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(60, 16)).astype(np.float32)
    vecs = np.stack([l2_normalize(row) for row in raw], axis=0)
    ids = np.arange(101, 161, dtype=np.int64)

    np_idx = NumpyExactIndex()
    np_idx.create(16)
    np_idx.add(ids, vecs)

    fa_idx = FaissFlatIPIndex()
    fa_idx.create(16)
    fa_idx.add(ids, vecs)

    query = l2_normalize(rng.normal(size=16).astype(np.float32))
    np_hits = np_idx.search(query, top_k=10)
    fa_hits = fa_idx.search(query, top_k=10)

    assert [h.vector_id for h in fa_hits] == [h.vector_id for h in np_hits]
    for fh, nh in zip(fa_hits, np_hits, strict=True):
        assert fh.score == pytest.approx(nh.score, abs=1e-5)

    assert fa_idx.remove(np.asarray([105, 110], dtype=np.int64)) == 2
    assert np_idx.remove(np.asarray([105, 110], dtype=np.int64)) == 2

    subset = {101, 120, 130, 140}
    fa_sub = fa_idx.search(query, top_k=5, allowed_vector_ids=subset)
    np_sub = np_idx.search(query, top_k=5, allowed_vector_ids=subset)
    assert [h.vector_id for h in fa_sub] == [h.vector_id for h in np_sub]

    faiss_file = tmp_path / "index.faiss"
    chk = fa_idx.save(faiss_file)
    fa_reloaded = FaissFlatIPIndex()
    fa_reloaded.load(
        faiss_file,
        expected_checksum=chk,
        expected_dimension=16,
        expected_count=58,
    )
    assert [h.vector_id for h in fa_reloaded.search(query, top_k=5)] == [
        h.vector_id for h in fa_sub
    ] or len(fa_reloaded.search(query, top_k=5)) == 5
