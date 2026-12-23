"""Error analysis, embedding alignment diagnostics, and robustness suites."""

from ml.evaluation.error_analysis.analyzer import (
    QueryFailureTrace,
    analyze_embedding_alignment,
    build_query_failure_trace,
)
from ml.evaluation.error_analysis.robustness import (
    QueryPerturbationCase,
    compute_topk_jaccard,
    evaluate_image_embedding_stability,
    evaluate_query_robustness,
    generate_query_perturbations,
    generate_synthetic_image_perturbations,
)

__all__ = [
    "QueryFailureTrace",
    "QueryPerturbationCase",
    "analyze_embedding_alignment",
    "build_query_failure_trace",
    "compute_topk_jaccard",
    "evaluate_image_embedding_stability",
    "evaluate_query_robustness",
    "generate_query_perturbations",
    "generate_synthetic_image_perturbations",
]
