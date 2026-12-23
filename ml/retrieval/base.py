"""Shared vector index contract and result dataclasses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VectorHit:
    """Single nearest-neighbor retrieval hit with stable int64 vector ID."""

    vector_id: int
    score: float


@dataclass(frozen=True)
class VectorIndexInfo:
    """Runtime inspection metadata for a loaded or initialized vector index."""

    backend_type: str
    backend_version: str
    index_type: str
    similarity_metric: str
    dimension: int
    vector_count: int
    is_trained: bool


class VectorIndexBackend(ABC):
    """Abstract contract implemented by FAISS and NumPy exact retrieval backends."""

    backend_type: str
    index_type: str
    similarity_metric: str = "cosine_ip"

    @abstractmethod
    def create(self, dimension: int) -> None:
        """Initialize an empty index for the specified embedding dimension."""

    @abstractmethod
    def add(self, vector_ids: np.ndarray, vectors: np.ndarray) -> None:
        """Insert validated Float32 normalized vectors with unique int64 IDs."""

    @abstractmethod
    def remove(self, vector_ids: np.ndarray) -> int:
        """Remove vectors matching the provided int64 IDs; return count removed."""

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        *,
        allowed_vector_ids: set[int] | None = None,
        min_score: float | None = None,
    ) -> list[VectorHit]:
        """Search exact nearest neighbors ordered by descending similarity and vector_id."""

    @abstractmethod
    def save(self, artifact_path: Path) -> str:
        """Atomically serialize index artifact to disk and return its SHA-256 checksum."""

    @abstractmethod
    def load(
        self,
        artifact_path: Path,
        *,
        expected_checksum: str | None = None,
        expected_dimension: int | None = None,
        expected_count: int | None = None,
    ) -> None:
        """Verify checksum/structure and load serialized index artifact from disk."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all vectors while preserving the configured dimension."""

    @abstractmethod
    def get_vector_count(self) -> int:
        """Return total number of vectors currently indexed."""

    @abstractmethod
    def get_vector_ids(self) -> np.ndarray:
        """Return a copy of all currently indexed signed int64 vector IDs."""

    @abstractmethod
    def get_vectors_by_ids(self, vector_ids: set[int] | list[int]) -> dict[int, np.ndarray]:
        """Return copies of indexed Float32 unit vectors keyed by vector ID."""

    @abstractmethod
    def get_dimension(self) -> int:
        """Return configured vector dimensionality."""

    @abstractmethod
    def get_index_info(self) -> VectorIndexInfo:
        """Return backend, version, type, dimension, and count summary."""

    @abstractmethod
    def verify_integrity(self) -> bool:
        """Verify internal vector array/index integrity and ID consistency."""
