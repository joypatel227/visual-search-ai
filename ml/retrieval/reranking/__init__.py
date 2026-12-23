"""Explainable feature-based re-ranking, duplicate suppression, MMR, and diagnostics."""

from ml.retrieval.reranking.confidence import (
    RetrievalConfidenceSignals,
    evaluate_retrieval_confidence,
)
from ml.retrieval.reranking.dedup import (
    DeduplicatedCandidate,
    DeduplicationOutcome,
    suppress_duplicates,
)
from ml.retrieval.reranking.diversity import (
    DiversifiedSelection,
    apply_mmr_diversification,
)
from ml.retrieval.reranking.features import (
    RerankFeatureVector,
    compute_caption_phrase_score,
    compute_exact_filename_score,
    extract_candidate_features,
)
from ml.retrieval.reranking.reranker import (
    FeatureBasedReranker,
    FeatureContribution,
    RerankedItem,
)

__all__ = [
    "DeduplicatedCandidate",
    "DeduplicationOutcome",
    "DiversifiedSelection",
    "FeatureBasedReranker",
    "FeatureContribution",
    "RerankFeatureVector",
    "RerankedItem",
    "RetrievalConfidenceSignals",
    "apply_mmr_diversification",
    "compute_caption_phrase_score",
    "compute_exact_filename_score",
    "evaluate_retrieval_confidence",
    "extract_candidate_features",
    "suppress_duplicates",
]
