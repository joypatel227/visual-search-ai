"""Retrieval quality evaluation metrics (Hit Rate@K, Precision@K, Recall@K, MRR, nDCG@K)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from backend.app.modules.search.search_service import SearchFilterParams, SemanticSearchService


@dataclass(frozen=True)
class EvaluationQuery:
    """Labeled retrieval evaluation query supporting multi-relevant or zero-relevant targets."""

    query_id: str
    query: str
    category: str = "general"
    relevant_media_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class QueryEvaluationOutcome:
    """Computed metrics and retrieved summary for a single evaluation query."""

    query_id: str
    query: str
    category: str
    has_relevant_targets: bool
    relevant_count: int
    returned_count: int
    hits_in_top_k: int
    hit_rate_at_k: float | None
    precision_at_k: float | None
    recall_at_k: float | None
    reciprocal_rank_at_k: float | None
    ndcg_at_k: float | None
    first_relevant_rank: int | None
    top1_similarity: float | None
    mean_similarity: float | None
    total_ms: float
    top_hits: list[dict[str, Any]]


def compute_query_metrics(
    ranked_media_ids: Sequence[str],
    relevant_media_ids: set[str],
    k: int,
) -> dict[str, Any]:
    """Compute exact IR cutoff metrics for a single ranked result list.

    Queries with zero relevant targets (`len(relevant_media_ids) == 0`) represent
    negative/out-of-collection queries and return ``None`` for positive retrieval metrics so
    unrelated queries are analyzed separately rather than skewing macro averages.
    """
    if k < 1:
        raise ValueError("Cutoff k must be >= 1.")

    top_k_ids = list(ranked_media_ids[:k])
    relevant_count = len(relevant_media_ids)
    if relevant_count == 0:
        return {
            "has_relevant_targets": False,
            "relevant_count": 0,
            "hits_in_top_k": 0,
            "hit_rate_at_k": None,
            "precision_at_k": None,
            "recall_at_k": None,
            "reciprocal_rank_at_k": None,
            "ndcg_at_k": None,
            "first_relevant_rank": None,
        }

    hits = sum(1 for mid in top_k_ids if mid in relevant_media_ids)
    hit_rate = 1.0 if hits > 0 else 0.0
    precision = hits / float(k)
    recall = hits / float(relevant_count)

    first_rank: int | None = None
    dcg = 0.0
    for idx, mid in enumerate(top_k_ids):
        if mid in relevant_media_ids:
            if first_rank is None:
                first_rank = idx + 1
            dcg += 1.0 / math.log2(idx + 2)

    mrr = (1.0 / float(first_rank)) if first_rank is not None else 0.0
    ideal_hits = min(k, relevant_count)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    return {
        "has_relevant_targets": True,
        "relevant_count": relevant_count,
        "hits_in_top_k": hits,
        "hit_rate_at_k": round(hit_rate, 6),
        "precision_at_k": round(precision, 6),
        "recall_at_k": round(recall, 6),
        "reciprocal_rank_at_k": round(mrr, 6),
        "ndcg_at_k": round(ndcg, 6),
        "first_relevant_rank": first_rank,
    }


def aggregate_evaluation_outcomes(
    outcomes: Sequence[QueryEvaluationOutcome],
    *,
    k: int,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-query outcomes into macro retrieval metrics and negative-query stats."""
    positive = [o for o in outcomes if o.has_relevant_targets]
    negative = [o for o in outcomes if not o.has_relevant_targets]

    def _mean(vals: list[float | None]) -> float | None:
        present = [v for v in vals if v is not None]
        if not present:
            return None
        return round(sum(present) / len(present), 6)

    by_category_raw: dict[str, list[QueryEvaluationOutcome]] = defaultdict(list)
    for item in positive:
        by_category_raw[item.category].append(item)

    category_breakdown: dict[str, dict[str, Any]] = {}
    for cat, items in sorted(by_category_raw.items()):
        category_breakdown[cat] = {
            "query_count": len(items),
            f"hit_rate@{k}": _mean([i.hit_rate_at_k for i in items]),
            f"precision@{k}": _mean([i.precision_at_k for i in items]),
            f"recall@{k}": _mean([i.recall_at_k for i in items]),
            f"mrr@{k}": _mean([i.reciprocal_rank_at_k for i in items]),
            f"ndcg@{k}": _mean([i.ndcg_at_k for i in items]),
        }

    neg_top1_scores = [n.top1_similarity for n in negative if n.top1_similarity is not None]
    report: dict[str, Any] = {
        "cutoff_k": k,
        "total_queries": len(outcomes),
        "positive_query_count": len(positive),
        "negative_query_count": len(negative),
        "metrics_positive_queries": {
            f"hit_rate@{k}": _mean([o.hit_rate_at_k for o in positive]),
            f"precision@{k}": _mean([o.precision_at_k for o in positive]),
            f"recall@{k}": _mean([o.recall_at_k for o in positive]),
            f"mrr@{k}": _mean([o.reciprocal_rank_at_k for o in positive]),
            f"ndcg@{k}": _mean([o.ndcg_at_k for o in positive]),
        },
        "negative_query_summary": {
            "query_count": len(negative),
            "max_top1_similarity": round(max(neg_top1_scores), 6) if neg_top1_scores else None,
            "mean_top1_similarity": (
                round(sum(neg_top1_scores) / len(neg_top1_scores), 6) if neg_top1_scores else None
            ),
            "handling_policy": (
                "Queries with zero relevant images are excluded from Hit Rate/Precision/Recall/"
                "MRR/nDCG denominators and reported separately as raw top-1 similarity scores."
            ),
        },
        "category_breakdown": category_breakdown,
        "caveat": (
            "Preliminary smoke evaluation on a small local collection; scores reflect uncalibrated "
            "cosine similarity rather than benchmark accuracy or calibrated OOD detection."
        ),
        "queries": [
            {
                "query_id": o.query_id,
                "query": o.query,
                "category": o.category,
                "has_relevant_targets": o.has_relevant_targets,
                "relevant_count": o.relevant_count,
                "returned_count": o.returned_count,
                "hits_in_top_k": o.hits_in_top_k,
                f"hit_rate@{k}": o.hit_rate_at_k,
                f"precision@{k}": o.precision_at_k,
                f"recall@{k}": o.recall_at_k,
                f"mrr@{k}": o.reciprocal_rank_at_k,
                f"ndcg@{k}": o.ndcg_at_k,
                "first_relevant_rank": o.first_relevant_rank,
                "top1_similarity": o.top1_similarity,
                "mean_similarity": o.mean_similarity,
                "total_ms": o.total_ms,
                "top_hits": o.top_hits,
            }
            for o in outcomes
        ],
    }
    if metadata:
        report["metadata"] = metadata
    return report


def run_preliminary_evaluation(
    search_service: SemanticSearchService,
    queries: Sequence[EvaluationQuery],
    *,
    index_id: str | None = None,
    k: int = 5,
    filters: SearchFilterParams | None = None,
    allow_stale: bool = False,
) -> dict[str, Any]:
    """Execute labeled text-to-image queries against a live index and compute metrics."""
    outcomes: list[QueryEvaluationOutcome] = []
    index_meta: dict[str, Any] = {}

    for item in queries:
        bundle = search_service.search_by_text(
            query=item.query,
            index_id=index_id,
            top_k=k,
            filters=filters,
            allow_stale=allow_stale,
        )
        if not index_meta:
            idx = bundle.index
            index_meta = {
                "index_id": idx.id,
                "index_name": idx.index_name,
                "backend_type": idx.backend_type,
                "model_id": idx.model_id,
                "model_identifier": idx.model.model_identifier if idx.model else None,
                "model_revision": idx.model.model_revision if idx.model else None,
                "indexed_vector_count": idx.vector_count,
                "cutoff_k": k,
            }

        ranked_ids = [hit.media_id for hit in bundle.hits]
        scores = [hit.similarity_score for hit in bundle.hits]
        relevant_set = set(item.relevant_media_ids)
        metrics = compute_query_metrics(ranked_ids, relevant_set, k)

        outcomes.append(
            QueryEvaluationOutcome(
                query_id=item.query_id,
                query=item.query,
                category=item.category,
                has_relevant_targets=bool(metrics["has_relevant_targets"]),
                relevant_count=int(metrics["relevant_count"]),
                returned_count=len(bundle.hits),
                hits_in_top_k=int(metrics["hits_in_top_k"]),
                hit_rate_at_k=metrics["hit_rate_at_k"],
                precision_at_k=metrics["precision_at_k"],
                recall_at_k=metrics["recall_at_k"],
                reciprocal_rank_at_k=metrics["reciprocal_rank_at_k"],
                ndcg_at_k=metrics["ndcg_at_k"],
                first_relevant_rank=metrics["first_relevant_rank"],
                top1_similarity=round(scores[0], 6) if scores else None,
                mean_similarity=round(sum(scores) / len(scores), 6) if scores else None,
                total_ms=bundle.total_ms,
                top_hits=[
                    {
                        "rank": hit.rank,
                        "media_id": hit.media_id,
                        "filename": hit.original_filename,
                        "score": hit.similarity_score,
                        "relevant": hit.media_id in relevant_set,
                    }
                    for hit in bundle.hits
                ],
            )
        )

    return aggregate_evaluation_outcomes(outcomes, k=k, metadata=index_meta)
