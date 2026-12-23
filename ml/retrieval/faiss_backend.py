"""FAISS exact inner-product backend using IndexIDMap2(IndexFlatIP)."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.core.exceptions import (
    IndexCorruptionError,
    ValidationAppError,
    VectorBackendUnavailableError,
)
from ml.retrieval.base import VectorHit, VectorIndexBackend, VectorIndexInfo
from ml.retrieval.validation import (
    compute_file_sha256,
    validate_vector_ids,
    validate_vectors_for_index,
)


def is_faiss_available() -> bool:
    """Return True if the faiss Python module is importable."""
    return importlib.util.find_spec("faiss") is not None


def _import_faiss() -> Any:
    if not is_faiss_available():
        raise VectorBackendUnavailableError(
            "FAISS backend is unavailable because 'faiss-cpu' is not installed in this environment."
        )
    return importlib.import_module("faiss")


class FaissFlatIPIndex(VectorIndexBackend):
    """Exact inner-product retrieval backend backed by faiss.IndexIDMap2(IndexFlatIP)."""

    backend_type = "faiss"
    index_type = "IndexIDMap2(IndexFlatIP)"
    similarity_metric = "cosine_ip"

    def __init__(self, dimension: int | None = None) -> None:
        self._faiss = _import_faiss()
        self._dimension: int = 0
        self._index: Any = None
        self._known_ids: set[int] = set()
        if dimension is not None:
            self.create(dimension)

    def _ensure_created(self) -> None:
        if self._index is None or self._dimension <= 0:
            raise ValidationAppError("FAISS index has not been created or loaded yet.")

    def create(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValidationAppError("Index dimension must be positive.")
        self._dimension = int(dimension)
        flat = self._faiss.IndexFlatIP(self._dimension)
        self._index = self._faiss.IndexIDMap2(flat)
        self._known_ids = set()

    def _sync_known_ids_from_index(self) -> None:
        if self._index is None:
            self._known_ids = set()
            return
        raw_ids = self._faiss.vector_to_array(self._index.id_map)
        self._known_ids = {int(v) for v in raw_ids.tolist()}

    def add(self, vector_ids: np.ndarray, vectors: np.ndarray) -> None:
        self._ensure_created()
        ids = validate_vector_ids(vector_ids)
        vecs = validate_vectors_for_index(vectors, expected_dim=self._dimension, allow_batch=True)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if ids.shape[0] != vecs.shape[0]:
            raise ValidationAppError(
                f"Mismatched batch sizes: {ids.shape[0]} IDs vs {vecs.shape[0]} vectors."
            )

        for vid in ids.tolist():
            if int(vid) in self._known_ids:
                raise ValidationAppError(
                    f"Vector ID {vid} already exists in FAISS index.",
                    error_code="duplicate_vector_id",
                )

        self._index.add_with_ids(vecs, ids)
        self._known_ids.update(int(v) for v in ids.tolist())

    def remove(self, vector_ids: np.ndarray) -> int:
        self._ensure_created()
        if self.get_vector_count() == 0:
            return 0
        ids = validate_vector_ids(vector_ids)
        present = np.array(
            [int(v) for v in ids.tolist() if int(v) in self._known_ids], dtype=np.int64
        )
        if present.size == 0:
            return 0
        selector = self._faiss.IDSelectorBatch(present)
        removed = int(self._index.remove_ids(selector))
        self._sync_known_ids_from_index()
        return removed

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        *,
        allowed_vector_ids: set[int] | None = None,
        min_score: float | None = None,
    ) -> list[VectorHit]:
        self._ensure_created()
        if top_k <= 0:
            raise ValidationAppError("top_k must be a positive integer.")
        if min_score is not None and (min_score < -1.0 or min_score > 1.0):
            raise ValidationAppError("min_score threshold must be within [-1.0, 1.0].")

        query = validate_vectors_for_index(
            query_vector,
            expected_dim=self._dimension,
            allow_batch=False,
        )
        total = self.get_vector_count()
        if total == 0:
            return []

        query_2d = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)

        if allowed_vector_ids is not None:
            eligible = np.array(
                sorted(vid for vid in allowed_vector_ids if vid in self._known_ids),
                dtype=np.int64,
            )
            if eligible.size == 0:
                return []
            k_eff = min(top_k, int(eligible.size))
            if hasattr(self._faiss, "SearchParameters"):
                selector = self._faiss.IDSelectorBatch(eligible)
                params = self._faiss.SearchParameters(sel=selector)
                scores, ids = self._index.search(query_2d, k_eff, params=params)
            else:
                # Exact fallback over reconstructed eligible subset
                reconstructed = np.ascontiguousarray(
                    np.vstack([self._index.reconstruct(int(vid)) for vid in eligible]),
                    dtype=np.float32,
                )
                raw_scores = np.clip(np.matmul(reconstructed, query), -1.0, 1.0)
                pairs = [
                    (float(raw_scores[i]), int(eligible[i]))
                    for i in range(eligible.size)
                    if min_score is None or float(raw_scores[i]) >= min_score
                ]
                pairs.sort(key=lambda item: (-item[0], item[1]))
                return [VectorHit(vector_id=vid, score=sc) for sc, vid in pairs[:top_k]]
        else:
            k_eff = min(top_k, total)
            scores, ids = self._index.search(query_2d, k_eff)

        hits: list[tuple[float, int]] = []
        for raw_score, raw_id in zip(scores[0].tolist(), ids[0].tolist(), strict=True):
            vid = int(raw_id)
            if vid < 0:
                continue  # Ignore FAISS -1 sentinel
            score = max(-1.0, min(1.0, float(raw_score)))
            if min_score is not None and score < min_score:
                continue
            hits.append((score, vid))

        hits.sort(key=lambda item: (-item[0], item[1]))
        return [VectorHit(vector_id=vid, score=sc) for sc, vid in hits[:top_k]]

    def save(self, artifact_path: Path) -> str:
        self._ensure_created()
        self.verify_integrity()
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = artifact_path.with_name(f".tmp_{artifact_path.name}_{os.getpid()}")
        try:
            self._faiss.write_index(self._index, str(temp_path))
            os.replace(temp_path, artifact_path)
            return compute_file_sha256(artifact_path)
        except Exception as exc:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise IndexCorruptionError("Failed to serialize FAISS vector index.") from exc

    def load(
        self,
        artifact_path: Path,
        *,
        expected_checksum: str | None = None,
        expected_dimension: int | None = None,
        expected_count: int | None = None,
    ) -> None:
        if not artifact_path.is_file():
            raise IndexCorruptionError("Serialized FAISS index file does not exist.")
        if expected_checksum is not None:
            actual_sha = compute_file_sha256(artifact_path)
            if actual_sha != expected_checksum:
                raise IndexCorruptionError("FAISS index failed SHA-256 checksum verification.")

        try:
            loaded = self._faiss.read_index(str(artifact_path))
        except Exception as exc:
            raise IndexCorruptionError("Corrupted FAISS index file.") from exc

        dim = int(loaded.d)
        count = int(loaded.ntotal)
        if expected_dimension is not None and dim != expected_dimension:
            raise IndexCorruptionError(
                f"Index dimension mismatch: expected {expected_dimension}, got {dim}."
            )
        if expected_count is not None and count != expected_count:
            raise IndexCorruptionError(
                f"Index vector count mismatch: expected {expected_count}, got {count}."
            )

        self._dimension = dim
        self._index = loaded
        self._sync_known_ids_from_index()
        self.verify_integrity()

    def reset(self) -> None:
        if self._dimension > 0:
            self.create(self._dimension)

    def get_vector_count(self) -> int:
        if self._index is None:
            return 0
        return int(self._index.ntotal)

    def get_vector_ids(self) -> np.ndarray:
        if self._index is None:
            return np.empty(0, dtype=np.int64)
        return np.asarray(self._faiss.vector_to_array(self._index.id_map), dtype=np.int64)

    def get_vectors_by_ids(self, vector_ids: set[int] | list[int]) -> dict[int, np.ndarray]:
        self._ensure_created()
        if not vector_ids or self.get_vector_count() == 0:
            return {}
        out: dict[int, np.ndarray] = {}
        for vid in sorted(int(v) for v in vector_ids):
            if vid in self._known_ids:
                out[vid] = np.ascontiguousarray(self._index.reconstruct(vid), dtype=np.float32)
        return out

    def get_dimension(self) -> int:
        return self._dimension

    def get_index_info(self) -> VectorIndexInfo:
        version = getattr(self._faiss, "__version__", "unknown")
        return VectorIndexInfo(
            backend_type=self.backend_type,
            backend_version=str(version),
            index_type=self.index_type,
            similarity_metric=self.similarity_metric,
            dimension=self._dimension,
            vector_count=self.get_vector_count(),
            is_trained=bool(getattr(self._index, "is_trained", True)),
        )

    def verify_integrity(self) -> bool:
        if self._index is None or self._dimension <= 0:
            raise IndexCorruptionError("FAISS index is uninitialized.")
        if int(self._index.d) != self._dimension:
            raise IndexCorruptionError("FAISS dimension mismatch.")
        self._sync_known_ids_from_index()
        if len(self._known_ids) != int(self._index.ntotal):
            raise IndexCorruptionError("FAISS ID map size mismatches ntotal.")
        return True
