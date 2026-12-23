"""Query failure attribution and cross-modal embedding alignment diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ml.evaluation.statistics.summary import distribution_to_dict, summarize_distribution


@dataclass(frozen=True)
class QueryFailureTrace:
    """Complete per-stage diagnostic record explaining why a query succeeded or regressed."""

    query_id: str
    query_text: str | None
    category: str
    query_intent: str
    relevant_media_ids: list[str]
    dense_top_hits: list[dict[str, Any]]
    sparse_top_hits: list[dict[str, Any]]
    detector_label_hits_in_pool: dict[str, list[str]]
    fused_top_hits: list[dict[str, Any]]
    final_top_hits: list[dict[str, Any]]
    applied_constraints: list[str]
    root_cause_category: str
    root_cause_detail: str
    recommended_fix: str


def build_query_failure_trace(
    *,
    query_id: str,
    query_text: str | None,
    category: str,
    query_intent: str,
    relevant_media_ids: Sequence[str],
    dense_top_hits: Sequence[dict[str, Any]],
    sparse_top_hits: Sequence[dict[str, Any]],
    detector_label_hits_in_pool: dict[str, list[str]],
    fused_top_hits: Sequence[dict[str, Any]],
    final_top_hits: Sequence[dict[str, Any]],
    applied_constraints: Sequence[str],
    root_cause_category: str,
    root_cause_detail: str,
    recommended_fix: str,
) -> QueryFailureTrace:
    """Assemble transparent per-stage forensic trace without guessing unprinted state."""
    return QueryFailureTrace(
        query_id=query_id,
        query_text=query_text,
        category=category,
        query_intent=query_intent,
        relevant_media_ids=list(relevant_media_ids),
        dense_top_hits=list(dense_top_hits),
        sparse_top_hits=list(sparse_top_hits),
        detector_label_hits_in_pool=detector_label_hits_in_pool,
        fused_top_hits=list(fused_top_hits),
        final_top_hits=list(final_top_hits),
        applied_constraints=list(applied_constraints),
        root_cause_category=root_cause_category,
        root_cause_detail=root_cause_detail,
        recommended_fix=recommended_fix,
    )


def analyze_embedding_alignment(
    *,
    positive_similarities: Sequence[float],
    negative_similarities: Sequence[float],
    hard_negative_similarities: Sequence[float] = (),
    embeddings_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quantify positive vs negative cosine margin, distribution overlap, & optional PCA."""
    pos_vals = [float(x) for x in positive_similarities]
    neg_vals = [float(x) for x in negative_similarities]
    hn_vals = [float(x) for x in hard_negative_similarities]

    pos_sum = summarize_distribution(pos_vals)
    neg_sum = summarize_distribution(neg_vals)
    hn_sum = summarize_distribution(hn_vals) if hn_vals else None

    margin: float | None = None
    overlap_fraction: float | None = None
    if pos_sum.mean is not None and neg_sum.mean is not None:
        margin = round(pos_sum.mean - neg_sum.mean, 6)
        neg_max = max(neg_vals)
        pos_min = min(pos_vals)
        if neg_max >= pos_min:
            n_overlap_neg = sum(1 for v in neg_vals if v >= pos_min)
            n_overlap_pos = sum(1 for v in pos_vals if v <= neg_max)
            overlap_fraction = round(
                (n_overlap_neg + n_overlap_pos) / float(len(pos_vals) + len(neg_vals)), 6
            )
        else:
            overlap_fraction = 0.0

    pca_diag: dict[str, Any] | None = None
    if (
        embeddings_matrix is not None
        and embeddings_matrix.ndim == 2
        and embeddings_matrix.shape[0] >= 3
    ):
        from sklearn.decomposition import PCA

        n_comp = min(2, int(embeddings_matrix.shape[0]), int(embeddings_matrix.shape[1]))
        pca = PCA(n_components=n_comp, random_state=42)
        coords = pca.fit_transform(embeddings_matrix.astype(np.float32, copy=False))
        pca_diag = {
            "n_samples": int(embeddings_matrix.shape[0]),
            "n_components": n_comp,
            "explained_variance_ratio": [round(float(x), 6) for x in pca.explained_variance_ratio_],
            "sample_coords_preview": [[round(float(c), 4) for c in row] for row in coords[:5]],
            "caveat": (
                "Exploratory low-dimensional PCA projection only; 2D variance ratio does not "
                "prove semantic cluster separability in 512-d embedding space."
            ),
        }

    return {
        "positive_pairs": distribution_to_dict(pos_sum),
        "negative_pairs": distribution_to_dict(neg_sum),
        "hard_negative_pairs": distribution_to_dict(hn_sum) if hn_sum else None,
        "positive_minus_negative_mean_margin": margin,
        "similarity_overlap_fraction": overlap_fraction,
        "pca_exploratory": pca_diag,
    }
