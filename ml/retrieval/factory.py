"""Backend selection factory and bounded in-memory loaded index cache."""

from __future__ import annotations

import threading
from collections import OrderedDict

from backend.app.core.exceptions import ValidationAppError, VectorBackendUnavailableError
from ml.retrieval.base import VectorIndexBackend
from ml.retrieval.faiss_backend import FaissFlatIPIndex, is_faiss_available
from ml.retrieval.numpy_backend import NumpyExactIndex


def resolve_backend_type(preference: str = "auto") -> str:
    """Resolve requested vector backend explicitly without hiding fallback choices."""
    pref = preference.strip().lower()
    if pref == "numpy":
        return "numpy"
    if pref == "faiss":
        if not is_faiss_available():
            raise VectorBackendUnavailableError(
                "FAISS backend requested, but 'faiss-cpu' is not installed."
            )
        return "faiss"
    if pref == "auto":
        return "faiss" if is_faiss_available() else "numpy"
    raise ValidationAppError(
        f"Unsupported vector backend '{preference}'. Supported: auto, faiss, numpy."
    )


def create_vector_backend(
    backend_type: str,
    *,
    dimension: int | None = None,
) -> VectorIndexBackend:
    """Instantiate a concrete vector index backend."""
    resolved = backend_type.strip().lower()
    if resolved == "faiss":
        return FaissFlatIPIndex(dimension=dimension)
    if resolved == "numpy":
        return NumpyExactIndex(dimension=dimension)
    raise ValidationAppError(f"Unknown vector index backend '{backend_type}'.")


class LoadedIndexRegistry:
    """Bounded thread-safe cache of loaded vector indexes and per-index operation locks."""

    def __init__(self, *, max_loaded: int = 4) -> None:
        self.max_loaded = max(1, max_loaded)
        self._guard = threading.RLock()
        self._loaded: OrderedDict[str, tuple[str, VectorIndexBackend]] = OrderedDict()
        self._index_locks: dict[str, threading.RLock] = {}

    def get_index_lock(self, index_id: str) -> threading.RLock:
        with self._guard:
            lock = self._index_locks.get(index_id)
            if lock is None:
                lock = threading.RLock()
                self._index_locks[index_id] = lock
            return lock

    def get(self, index_id: str, generation: str) -> VectorIndexBackend | None:
        with self._guard:
            entry = self._loaded.get(index_id)
            if entry is None or entry[0] != generation:
                return None
            self._loaded.move_to_end(index_id)
            return entry[1]

    def put(self, index_id: str, generation: str, backend: VectorIndexBackend) -> None:
        with self._guard:
            self._loaded[index_id] = (generation, backend)
            self._loaded.move_to_end(index_id)
            while len(self._loaded) > self.max_loaded:
                evicted_id, (_gen, old_backend) = self._loaded.popitem(last=False)
                if evicted_id != index_id:
                    old_backend.reset()

    def evict(self, index_id: str) -> None:
        with self._guard:
            entry = self._loaded.pop(index_id, None)
            if entry is not None:
                entry[1].reset()

    def clear(self) -> None:
        with self._guard:
            for _gen, backend in self._loaded.values():
                backend.reset()
            self._loaded.clear()
