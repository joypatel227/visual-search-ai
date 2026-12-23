"""Hybrid dense-sparse candidate structures, score normalization, RRF, and profiles."""

from ml.retrieval.hybrid.fusion import (
    ChannelCandidate,
    FusedCandidate,
    NormalizationMethod,
    compute_rrf,
    compute_weighted_score_fusion,
    convert_fts5_bm25_to_positive_relevance,
    normalize_channel_scores,
)
from ml.retrieval.hybrid.profiles import (
    RETRIEVAL_PROFILES,
    RetrievalProfileSpec,
    get_retrieval_profile,
    list_retrieval_profiles,
)

__all__ = [
    "RETRIEVAL_PROFILES",
    "ChannelCandidate",
    "FusedCandidate",
    "NormalizationMethod",
    "RetrievalProfileSpec",
    "compute_rrf",
    "compute_weighted_score_fusion",
    "convert_fts5_bm25_to_positive_relevance",
    "get_retrieval_profile",
    "list_retrieval_profiles",
    "normalize_channel_scores",
]
