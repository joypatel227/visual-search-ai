"""Embedding mathematics, validation, and atomic NumPy persistence utilities."""

from ml.embeddings.math import (
    EmbeddingMathError,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    l2_norm,
    l2_normalize,
    pairwise_cosine_similarity,
    validate_embedding_array,
)
from ml.embeddings.storage import (
    EmbeddingStorageError,
    compute_embedding_checksum,
    load_embedding_npy,
    save_embedding_npy,
)

__all__ = [
    "EmbeddingMathError",
    "EmbeddingStorageError",
    "compute_embedding_checksum",
    "cosine_similarity",
    "dot_product",
    "euclidean_distance",
    "l2_norm",
    "l2_normalize",
    "load_embedding_npy",
    "pairwise_cosine_similarity",
    "save_embedding_npy",
    "validate_embedding_array",
]
