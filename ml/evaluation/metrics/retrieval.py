"""Comprehensive Phase 09 retrieval evaluation metrics across cutoffs K and denominators."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievalQueryJudgments:
    """Standardized relevance ground truth for one retrieval query."""

    query_id: str
    query_text: str
    category: str = "general"
    relevant_media_ids: tuple[str, ...] = field(default_factory=tuple)
    graded_relevance: dict[str, float] = field(default_factory=dict)
    hard_negative_media_ids: tuple[str, ...] = field(default_factory=tuple)
    is_no_match: bool = False
    paraphrase_group: str | None = None
    split: str = "dev"


@dataclass(frozen=True)
class QueryRetrievalScorecard:
    """Exact per-query retrieval metrics and denominator flags."""

    query_id: str
    category: str
    has_relevant_targets: bool
    is_no_match: bool
    relevant_count: int
    returned_count: int
    candidate_pool_count: int
    cutoff_k: int
    hit_rate_at_k: float | None
    precision_at_k: float | None
    recall_at_k: float | None
    reciprocal_rank_at_k: float | None
    average_precision_at_k: float | None
    dcg_at_k: float | None
    ndcg_at_k: float | None
    candidate_recall_at_pool: float | None
    duplicate_rate_at_k: float
    hard_negative_top1_intrusion: bool
    hard_negative_topk_rate: float | None
    constraint_satisfied: bool | None
    no_match_false_positive: bool | None
    no_match_false_negative: bool | None
    first_relevant_rank: int | None
    top1_score: float | None


def _relevance_weight(media_id: str, rel_set: set[str], graded: Mapping[str, float]) -> float:
    if graded:
        return max(0.0, float(graded.get(media_id, 1.0 if media_id in rel_set else 0.0)))
    return 1.0 if media_id in rel_set else 0.0


def evaluate_single_query_metrics(
    *,
    query: RetrievalQueryJudgments,
    ranked_media_ids: Sequence[str],
    ranked_scores: Sequence[float] = (),
    candidate_pool_ids: Sequence[str] | None = None,
    media_sha256s: Sequence[str] = (),
    constraint_satisfied: bool | None = None,
    no_match_triggered: bool = False,
    k: int = 5,
    corpus_size: int | None = None,
) -> QueryRetrievalScorecard:
    """Compute mathematically exact binary or graded IR metrics with explicit denominators.

    Supports K > corpus_size cleanly (Precision@K divides by K per IR standard, while
    Recall@K divides by |Relevant| and IDCG@K sums over min(K, |Relevant|) ideal positions).
    Zero-relevant (no-match) queries return None for Hit/P/R/MRR/MAP/nDCG so positive
    retrieval denominators remain strictly unpolluted, while reporting no-match FP/FN rates.
    """
    if k < 1:
        raise ValueError("Cutoff k must be >= 1.")

    effective_graded = {
        mid: float(score) for mid, score in query.graded_relevance.items() if float(score) > 0.0
    }
    rel_set = set(query.relevant_media_ids) | set(effective_graded.keys())
    has_rel = len(rel_set) > 0

    top_k = list(ranked_media_ids[:k])
    returned_count = len(ranked_media_ids)

    # Duplicate rate within top_k (by identical ID or identical content checksum)
    if top_k:
        if media_sha256s and len(media_sha256s) >= len(top_k):
            keys = [
                f"sha:{sha}" if sha else f"id:{mid}"
                for mid, sha in zip(top_k, media_sha256s[: len(top_k)], strict=True)
            ]
        else:
            keys = [f"id:{mid}" for mid in top_k]
        dup_rate = max(0, len(keys) - len(set(keys))) / float(len(keys))
    else:
        dup_rate = 0.0

    hn_set = set(query.hard_negative_media_ids)
    hn_top1 = bool(top_k and top_k[0] in hn_set)
    hn_topk_rate = (
        round(sum(1 for m in top_k if m in hn_set) / float(len(top_k)), 6)
        if hn_set and top_k
        else (0.0 if hn_set else None)
    )

    pool_list = (
        list(candidate_pool_ids) if candidate_pool_ids is not None else list(ranked_media_ids)
    )
    pool_set = set(pool_list)

    if not has_rel:
        is_nm_fp = (
            bool(not no_match_triggered and returned_count > 0) if query.is_no_match else None
        )
        return QueryRetrievalScorecard(
            query_id=query.query_id,
            category=query.category,
            has_relevant_targets=False,
            is_no_match=query.is_no_match,
            relevant_count=0,
            returned_count=returned_count,
            candidate_pool_count=len(pool_set),
            cutoff_k=k,
            hit_rate_at_k=None,
            precision_at_k=None,
            recall_at_k=None,
            reciprocal_rank_at_k=None,
            average_precision_at_k=None,
            dcg_at_k=None,
            ndcg_at_k=None,
            candidate_recall_at_pool=None,
            duplicate_rate_at_k=round(dup_rate, 6),
            hard_negative_top1_intrusion=hn_top1,
            hard_negative_topk_rate=hn_topk_rate,
            constraint_satisfied=constraint_satisfied,
            no_match_false_positive=is_nm_fp,
            no_match_false_negative=None,
            first_relevant_rank=None,
            top1_score=round(float(ranked_scores[0]), 6) if ranked_scores else None,
        )

    # Deduplicate ranked media IDs cleanly when scoring unique relevant retrieval gains
    seen_scored: set[str] = set()
    hits = 0
    sum_prec = 0.0
    first_rank: int | None = None
    dcg = 0.0

    for idx, mid in enumerate(top_k, start=1):
        rel_val = 0.0 if mid in seen_scored else _relevance_weight(mid, rel_set, effective_graded)
        seen_scored.add(mid)
        if rel_val > 0.0:
            hits += 1
            if first_rank is None:
                first_rank = idx
            sum_prec += hits / float(idx)
            gain = (2.0**rel_val) - 1.0 if effective_graded else 1.0
            dcg += gain / math.log2(idx + 1)

    rel_count = len(rel_set)
    hit_rate = 1.0 if hits > 0 else 0.0
    # Precision divides by requested K (standard TREC/IR convention even if K > corpus)
    precision = hits / float(k)
    recall = hits / float(rel_count)
    rr = (1.0 / float(first_rank)) if first_rank is not None else 0.0
    ap = sum_prec / float(min(rel_count, k))

    ideal_weights = sorted(
        [_relevance_weight(mid, rel_set, effective_graded) for mid in rel_set],
        reverse=True,
    )[:k]
    idcg = sum(
        (((2.0**w) - 1.0 if effective_graded else 1.0) / math.log2(idx + 1))
        for idx, w in enumerate(ideal_weights, start=1)
    )
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    cand_recall = len(pool_set & rel_set) / float(rel_count)
    nm_fn = bool(no_match_triggered or returned_count == 0)

    return QueryRetrievalScorecard(
        query_id=query.query_id,
        category=query.category,
        has_relevant_targets=True,
        is_no_match=query.is_no_match,
        relevant_count=rel_count,
        returned_count=returned_count,
        candidate_pool_count=len(pool_set),
        cutoff_k=k,
        hit_rate_at_k=round(hit_rate, 6),
        precision_at_k=round(precision, 6),
        recall_at_k=round(recall, 6),
        reciprocal_rank_at_k=round(rr, 6),
        average_precision_at_k=round(ap, 6),
        dcg_at_k=round(dcg, 6),
        ndcg_at_k=round(ndcg, 6),
        candidate_recall_at_pool=round(cand_recall, 6),
        duplicate_rate_at_k=round(dup_rate, 6),
        hard_negative_top1_intrusion=hn_top1,
        hard_negative_topk_rate=hn_topk_rate,
        constraint_satisfied=constraint_satisfied,
        no_match_false_positive=None,
        no_match_false_negative=nm_fn,
        first_relevant_rank=first_rank,
        top1_score=round(float(ranked_scores[0]), 6) if ranked_scores else None,
    )


def _mean_non_none(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return round(sum(clean) / float(len(clean)), 6)


def aggregate_retrieval_scorecards(
    scorecards: Sequence[QueryRetrievalScorecard],
    *,
    k: int,
) -> dict[str, Any]:
    """Aggregate query scorecards while reporting explicit denominators for every metric."""
    pos = [s for s in scorecards if s.has_relevant_targets]
    neg = [s for s in scorecards if s.is_no_match]
    hn_eligible = [s for s in scorecards if s.hard_negative_topk_rate is not None]
    const_eligible = [s for s in scorecards if s.constraint_satisfied is not None]

    return {
        "cutoff_k": k,
        "denominators": {
            "total_queries": len(scorecards),
            "positive_queries": len(pos),
            "no_match_queries": len(neg),
            "hard_negative_queries": len(hn_eligible),
            "constrained_queries": len(const_eligible),
        },
        "positive_metrics": {
            f"hit_rate@{k}": _mean_non_none([s.hit_rate_at_k for s in pos]),
            f"precision@{k}": _mean_non_none([s.precision_at_k for s in pos]),
            f"recall@{k}": _mean_non_none([s.recall_at_k for s in pos]),
            f"mrr@{k}": _mean_non_none([s.reciprocal_rank_at_k for s in pos]),
            f"map@{k}": _mean_non_none([s.average_precision_at_k for s in pos]),
            f"dcg@{k}": _mean_non_none([s.dcg_at_k for s in pos]),
            f"ndcg@{k}": _mean_non_none([s.ndcg_at_k for s in pos]),
            "candidate_recall_at_pool": _mean_non_none([s.candidate_recall_at_pool for s in pos]),
            "no_match_false_negative_rate": _mean_non_none(
                [1.0 if s.no_match_false_negative else 0.0 for s in pos]
            ),
        },
        "safety_and_constraint_metrics": {
            f"duplicate_rate@{k}": _mean_non_none([s.duplicate_rate_at_k for s in scorecards]),
            "hard_negative_top1_intrusion_rate": (
                round(
                    sum(1 for s in hn_eligible if s.hard_negative_top1_intrusion)
                    / len(hn_eligible),
                    6,
                )
                if hn_eligible
                else None
            ),
            f"hard_negative_rate@{k}": _mean_non_none(
                [s.hard_negative_topk_rate for s in hn_eligible]
            ),
            "constraint_satisfaction_rate": (
                round(
                    sum(1 for s in const_eligible if s.constraint_satisfied) / len(const_eligible),
                    6,
                )
                if const_eligible
                else None
            ),
            "no_match_false_positive_rate": (
                round(sum(1 for s in neg if s.no_match_false_positive) / len(neg), 6)
                if neg
                else None
            ),
        },
    }


def evaluate_multi_cutoff_metrics(
    queries: Sequence[RetrievalQueryJudgments],
    ranked_results_by_qid: Mapping[str, Sequence[str]],
    *,
    cutoffs: Sequence[int] = (1, 3, 5, 10, 20),
    scores_by_qid: Mapping[str, Sequence[float]] | None = None,
    candidate_pools_by_qid: Mapping[str, Sequence[str]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Compute exact retrieval summaries cleanly across K in {1, 3, 5, 10, 20}."""
    out: dict[int, dict[str, Any]] = {}
    for k in cutoffs:
        cards = [
            evaluate_single_query_metrics(
                query=q,
                ranked_media_ids=ranked_results_by_qid.get(q.query_id, ()),
                ranked_scores=(scores_by_qid or {}).get(q.query_id, ()),
                candidate_pool_ids=(candidate_pools_by_qid or {}).get(q.query_id),
                k=k,
            )
            for q in queries
        ]
        out[int(k)] = aggregate_retrieval_scorecards(cards, k=k)
    return out
