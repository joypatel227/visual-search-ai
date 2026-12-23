"""Re-exports Phase 08 hybrid re-ranking, deduplication, and diversification utilities."""

from ml.retrieval.reranking import (
    DeduplicatedCandidate,
    DeduplicationOutcome,
    DiversifiedSelection,
    FeatureBasedReranker,
    FeatureContribution,
    RerankedItem,
    RerankFeatureVector,
    RetrievalConfidenceSignals,
    apply_mmr_diversification,
    compute_caption_phrase_score,
    compute_exact_filename_score,
    evaluate_retrieval_confidence,
    extract_candidate_features,
    suppress_duplicates,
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
