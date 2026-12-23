"""Exact inner-product reference vector index implemented with NumPy."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from backend.app.core.exceptions import IndexCorruptionError, ValidationAppError
from ml.retrieval.base import VectorHit, VectorIndexBackend, VectorIndexInfo
from ml.retrieval.validation import (
    compute_file_sha256,
    validate_vector_ids,
    validate_vectors_for_index,
)


class NumpyExactIndex(VectorIndexBackend):
    """Exact Float32 inner-product retrieval backend using pure NumPy."""

    backend_type = "numpy"
    index_type = "FlatIP"
    similarity_metric = "cosine_ip"

    def __init__(self, dimension: int | None = None) -> None:
        self._dimension: int = 0
        self._ids: np.ndarray = np.empty((0,), dtype=np.int64)
        self._vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._id_to_pos: dict[int, int] = {}
        if dimension is not None:
            self.create(dimension)

    def _ensure_created(self) -> None:
        if self._dimension <= 0:
            raise ValidationAppError("Vector index has not been created or loaded yet.")

    def create(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValidationAppError("Index dimension must be positive.")
        self._dimension = int(dimension)
        self._ids = np.empty((0,), dtype=np.int64)
        self._vectors = np.empty((0, self._dimension), dtype=np.float32)
        self._id_to_pos = {}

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
            if int(vid) in self._id_to_pos:
                raise ValidationAppError(
                    f"Vector ID {vid} already exists in index.",
                    error_code="duplicate_vector_id",
                )

        start_pos = int(self._ids.shape[0])
        self._ids = np.ascontiguousarray(np.concatenate([self._ids, ids], axis=0), dtype=np.int64)
        self._vectors = np.ascontiguousarray(
            np.vstack([self._vectors, vecs]) if start_pos > 0 else vecs,
            dtype=np.float32,
        )
        for offset, vid in enumerate(ids.tolist()):
            self._id_to_pos[int(vid)] = start_pos + offset

    def remove(self, vector_ids: np.ndarray) -> int:
        self._ensure_created()
        if self._ids.size == 0:
            return 0
        ids = validate_vector_ids(vector_ids)
        remove_set = {int(v) for v in ids.tolist() if int(v) in self._id_to_pos}
        if not remove_set:
            return 0

        keep_mask = np.array([int(v) not in remove_set for v in self._ids.tolist()], dtype=bool)
        self._ids = np.ascontiguousarray(self._ids[keep_mask], dtype=np.int64)
        self._vectors = np.ascontiguousarray(self._vectors[keep_mask], dtype=np.float32)
        self._id_to_pos = {int(v): idx for idx, v in enumerate(self._ids.tolist())}
        return len(remove_set)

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
        if self._ids.size == 0:
            return []

        if allowed_vector_ids is not None:
            if not allowed_vector_ids:
                return []
            positions = [
                self._id_to_pos[vid] for vid in sorted(allowed_vector_ids) if vid in self._id_to_pos
            ]
            if not positions:
                return []
            sub_ids = self._ids[positions]
            sub_vecs = self._vectors[positions]
        else:
            sub_ids = self._ids
            sub_vecs = self._vectors

        raw_scores = np.matmul(sub_vecs, query)
        scores = np.clip(raw_scores, -1.0, 1.0)

        candidates: list[tuple[float, int]] = []
        for idx, score_val in enumerate(scores.tolist()):
            score = float(score_val)
            if min_score is not None and score < min_score:
                continue
            candidates.append((score, int(sub_ids[idx])))

        candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        return [VectorHit(vector_id=vid, score=score) for score, vid in candidates[:top_k]]

    def save(self, artifact_path: Path) -> str:
        self._ensure_created()
        self.verify_integrity()
        if artifact_path.suffix.lower() != ".npz":
            raise ValidationAppError("NumPy index artifact path must end with '.npz'.")
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = artifact_path.with_name(f".tmp_{artifact_path.stem}_{os.getpid()}.npz")
        try:
            with temp_path.open("wb") as handle:
                np.savez(
                    handle,
                    dimension=np.array([self._dimension], dtype=np.int64),
                    ids=self._ids,
                    vectors=self._vectors,
                )
            os.replace(temp_path, artifact_path)
            return compute_file_sha256(artifact_path)
        except Exception as exc:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise IndexCorruptionError("Failed to serialize NumPy vector index.") from exc

    def load(
        self,
        artifact_path: Path,
        *,
        expected_checksum: str | None = None,
        expected_dimension: int | None = None,
        expected_count: int | None = None,
    ) -> None:
        if not artifact_path.is_file():
            raise IndexCorruptionError("Serialized NumPy index file does not exist.")
        if expected_checksum is not None:
            actual_sha = compute_file_sha256(artifact_path)
            if actual_sha != expected_checksum:
                raise IndexCorruptionError("Index artifact failed SHA-256 checksum verification.")

        try:
            with np.load(artifact_path, allow_pickle=False) as archive:
                if not {"dimension", "ids", "vectors"}.issubset(archive.files):
                    raise IndexCorruptionError("NumPy index archive is missing required arrays.")
                dim = int(archive["dimension"][0])
                ids = np.ascontiguousarray(archive["ids"], dtype=np.int64)
                vecs = np.ascontiguousarray(archive["vectors"], dtype=np.float32)
        except IndexCorruptionError:
            raise
        except Exception as exc:
            raise IndexCorruptionError("Corrupted NumPy index archive.") from exc

        if expected_dimension is not None and dim != expected_dimension:
            raise IndexCorruptionError(
                f"Index dimension mismatch: expected {expected_dimension}, got {dim}."
            )
        if expected_count is not None and ids.shape[0] != expected_count:
            raise IndexCorruptionError(
                f"Index vector count mismatch: expected {expected_count}, got {ids.shape[0]}."
            )

        self.create(dim)
        if ids.size > 0:
            try:
                self.add(ids, vecs)
            except ValidationAppError as exc:
                raise IndexCorruptionError(f"Loaded index contains invalid data: {exc}") from exc
        self.verify_integrity()

    def reset(self) -> None:
        if self._dimension > 0:
            self.create(self._dimension)

    def get_vector_count(self) -> int:
        return int(self._ids.shape[0])

    def get_vector_ids(self) -> np.ndarray:
        return self._ids.copy()

    def get_vectors_by_ids(self, vector_ids: set[int] | list[int]) -> dict[int, np.ndarray]:
        self._ensure_created()
        if not vector_ids or self._ids.size == 0:
            return {}
        out: dict[int, np.ndarray] = {}
        for vid in sorted(int(v) for v in vector_ids):
            pos = self._id_to_pos.get(vid)
            if pos is not None:
                out[vid] = np.ascontiguousarray(self._vectors[pos].copy(), dtype=np.float32)
        return out

    def get_dimension(self) -> int:
        return self._dimension

    def get_index_info(self) -> VectorIndexInfo:
        return VectorIndexInfo(
            backend_type=self.backend_type,
            backend_version=np.__version__,
            index_type=self.index_type,
            similarity_metric=self.similarity_metric,
            dimension=self._dimension,
            vector_count=self.get_vector_count(),
            is_trained=True,
        )

    def verify_integrity(self) -> bool:
        if self._dimension <= 0:
            raise IndexCorruptionError("Index dimension is uninitialized.")
        if self._ids.ndim != 1 or self._vectors.ndim != 2:
            raise IndexCorruptionError("Index array dimensions are invalid.")
        if self._ids.shape[0] != self._vectors.shape[0]:
            raise IndexCorruptionError("Vector ID count and matrix row count differ.")
        if self._vectors.shape[1] != self._dimension:
            raise IndexCorruptionError("Vector matrix column width mismatches index dimension.")
        if not self._vectors.flags["C_CONTIGUOUS"]:
            raise IndexCorruptionError("Vector matrix is not C-contiguous.")
        if self._ids.size > 0:
            try:
                validate_vector_ids(self._ids)
                validate_vectors_for_index(
                    self._vectors,
                    expected_dim=self._dimension,
                    allow_batch=True,
                )
            except ValidationAppError as exc:
                raise IndexCorruptionError(str(exc)) from exc
        return True
