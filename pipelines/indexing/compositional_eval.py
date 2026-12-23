"""Compositional multimodal retrieval evaluation comparing 6 zero-shot strategies.

Evaluates fixed a-priori baselines (never tuned on test queries) over manually verified
compositional queries covering attribute modification, multi-object composition, spatial
relationships (including Phase 05's 'mouse next to keyboard' regression), hard negatives,
negative concepts, ambiguous queries, and zero-relevant negative OOD queries.

Standard public multi-image compositional benchmarks such as CIRR and FashionIQ can be
integrated later via JSON/JSONL manifest loaders without automatic large-scale downloads.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from backend.app.modules.search.compositional_service import (
    CompositionalSearchBundle,
    CompositionalSearchService,
    SpatialConstraintSpec,
)
from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    SemanticSearchService,
)
from pipelines.indexing.retrieval_eval import (
    QueryEvaluationOutcome,
    aggregate_evaluation_outcomes,
    compute_query_metrics,
)


@dataclass(frozen=True)
class CompositionalEvalQuery:
    """Labeled compositional evaluation query with independent test-time relevance judgments."""

    query_id: str
    query: str
    category: str = "general"
    reference_media_id: str | None = None
    reference_region_id: str | None = None
    target_text: str | None = None
    source_description: str | None = None
    positive_concepts: tuple[str, ...] = field(default_factory=tuple)
    negative_concepts: tuple[str, ...] = field(default_factory=tuple)
    spatial_constraints: tuple[SpatialConstraintSpec, ...] = field(default_factory=tuple)
    relevant_media_ids: tuple[str, ...] = field(default_factory=tuple)
    hard_negative_media_ids: tuple[str, ...] = field(default_factory=tuple)
    exclude_reference_media: bool = True


def _score_single_outcome(
    *,
    item: CompositionalEvalQuery,
    ranked_media_ids: Sequence[str],
    scores: Sequence[float],
    total_ms: float,
    top_hits: list[dict[str, Any]],
    k: int,
) -> tuple[QueryEvaluationOutcome, dict[str, Any]]:
    rel_set = set(item.relevant_media_ids)
    hard_neg_set = set(item.hard_negative_media_ids)
    metrics = compute_query_metrics(ranked_media_ids, rel_set, k)

    ref_self_matched = bool(
        item.reference_media_id and item.reference_media_id in ranked_media_ids[:k]
    )
    hard_neg_rank: int | None = None
    for idx, mid in enumerate(ranked_media_ids[:k], start=1):
        if mid in hard_neg_set:
            hard_neg_rank = idx
            break
    hard_neg_intruded_top1 = bool(
        hard_neg_rank == 1
        and (metrics["first_relevant_rank"] is None or metrics["first_relevant_rank"] > 1)
    )

    outcome = QueryEvaluationOutcome(
        query_id=item.query_id,
        query=item.query,
        category=item.category,
        has_relevant_targets=bool(metrics["has_relevant_targets"]),
        relevant_count=int(metrics["relevant_count"]),
        returned_count=len(ranked_media_ids),
        hits_in_top_k=int(metrics["hits_in_top_k"]),
        hit_rate_at_k=metrics["hit_rate_at_k"],
        precision_at_k=metrics["precision_at_k"],
        recall_at_k=metrics["recall_at_k"],
        reciprocal_rank_at_k=metrics["reciprocal_rank_at_k"],
        ndcg_at_k=metrics["ndcg_at_k"],
        first_relevant_rank=metrics["first_relevant_rank"],
        top1_similarity=round(scores[0], 6) if scores else None,
        mean_similarity=round(sum(scores) / len(scores), 6) if scores else None,
        total_ms=total_ms,
        top_hits=top_hits,
    )
    extra = {
        "ref_self_matched": ref_self_matched,
        "hard_neg_rank": hard_neg_rank,
        "hard_neg_intruded_top1": hard_neg_intruded_top1,
    }
    return outcome, extra


def _bundle_to_outcome(
    item: CompositionalEvalQuery,
    bundle: CompositionalSearchBundle,
    k: int,
) -> tuple[QueryEvaluationOutcome, dict[str, Any]]:
    rel_set = set(item.relevant_media_ids)
    hard_neg_set = set(item.hard_negative_media_ids)
    ranked_ids = [h.parent_media_id for h in bundle.hits]
    scores = [h.final_score for h in bundle.hits]
    top_hits = [
        {
            "rank": h.rank,
            "media_id": h.parent_media_id,
            "filename": h.asset.original_filename,
            "final_score": h.final_score,
            "global_similarity": h.global_similarity,
            "region_similarity": h.region_similarity,
            "spatial_bonus": h.spatial_bonus,
            "negative_penalty": h.negative_concept_penalty,
            "all_spatial_satisfied": h.all_spatial_satisfied,
            "relevant": h.parent_media_id in rel_set,
            "hard_negative": h.parent_media_id in hard_neg_set,
        }
        for h in bundle.hits
    ]
    outcome, extra = _score_single_outcome(
        item=item,
        ranked_media_ids=ranked_ids,
        scores=scores,
        total_ms=bundle.total_ms,
        top_hits=top_hits,
        k=k,
    )
    extra["any_topk_spatial_satisfied"] = any(
        h.all_spatial_satisfied and bool(h.spatial_evidence) for h in bundle.hits
    )
    extra["top1_spatial_satisfied"] = bool(
        bundle.hits and bundle.hits[0].spatial_evidence and bundle.hits[0].all_spatial_satisfied
    )
    return outcome, extra


def _summarize_strategy(
    name: str,
    outcomes: list[QueryEvaluationOutcome],
    extras: list[dict[str, Any]],
    *,
    k: int,
) -> dict[str, Any]:
    report = aggregate_evaluation_outcomes(
        outcomes, k=k, metadata={"strategy": name, "cutoff_k": k}
    )
    pos_extras = [ex for oc, ex in zip(outcomes, extras, strict=True) if oc.has_relevant_targets]
    ref_queries = [ex for ex in pos_extras if ex.get("has_reference")]
    sp_queries = [ex for ex in pos_extras if ex.get("has_spatial")]
    hn_queries = [ex for ex in pos_extras if ex.get("has_hard_neg")]

    report["diagnostics"] = {
        "reference_self_match_count": sum(1 for ex in ref_queries if ex["ref_self_matched"]),
        "spatial_top1_satisfaction_rate": (
            round(
                sum(1 for ex in sp_queries if ex.get("top1_spatial_satisfied")) / len(sp_queries),
                6,
            )
            if sp_queries
            else None
        ),
        "spatial_topk_satisfaction_rate": (
            round(
                sum(1 for ex in sp_queries if ex.get("any_topk_spatial_satisfied"))
                / len(sp_queries),
                6,
            )
            if sp_queries
            else None
        ),
        "hard_negative_top1_intrusion_rate": (
            round(
                sum(1 for ex in hn_queries if ex.get("hard_neg_intruded_top1")) / len(hn_queries),
                6,
            )
            if hn_queries
            else None
        ),
    }
    return report


def evaluate_compositional_strategies(
    search_service: SemanticSearchService,
    comp_service: CompositionalSearchService,
    queries: Sequence[CompositionalEvalQuery],
    *,
    image_index_id: str | None = None,
    region_index_id: str | None = None,
    k: int = 5,
    allow_stale: bool = False,
    fixed_alpha: float = 0.5,
    fixed_beta: float = 0.5,
    fixed_text_diff_lambda: float = 1.0,
) -> dict[str, Any]:
    """Compare text_only, image_only, weighted_embedding, text_difference, context_aware, & spatial.

    All weights use documented fixed a-priori defaults rather than fitting on the test queries.
    """
    strategy_outcomes: dict[str, list[QueryEvaluationOutcome]] = defaultdict(list)
    strategy_extras: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_query_comparison: list[dict[str, Any]] = []

    for item in queries:
        query_row: dict[str, Any] = {
            "query_id": item.query_id,
            "query": item.query,
            "category": item.category,
            "has_relevant_targets": bool(item.relevant_media_ids),
            "strategies": {},
        }
        rel_set = set(item.relevant_media_ids)

        # 1. Text-only baseline
        text_prompt = item.target_text or item.query
        txt_bundle = search_service.search_by_text(
            query=text_prompt,
            index_id=image_index_id,
            top_k=k,
            filters=(ObjectSearchFilterParams() if item.exclude_reference_media else None),
            allow_stale=allow_stale,
        )
        # Re-evaluate text_only cleanly excluding reference if reference supplied
        if item.reference_media_id and item.exclude_reference_media:
            txt_comp = comp_service.search_concepts(
                query=text_prompt,
                retrieval_domain="image",
                image_index_id=image_index_id,
                top_k=k + 1,
                allow_stale=allow_stale,
                exact_candidate_scan=True,
            )
            filtered_hits = [
                h for h in txt_comp.hits if h.parent_media_id != item.reference_media_id
            ][:k]
            ranked_t = [h.parent_media_id for h in filtered_hits]
            scores_t = [h.final_score for h in filtered_hits]
            top_t = [
                {
                    "rank": idx + 1,
                    "media_id": h.parent_media_id,
                    "filename": h.asset.original_filename,
                    "final_score": h.final_score,
                    "relevant": h.parent_media_id in rel_set,
                }
                for idx, h in enumerate(filtered_hits)
            ]
            t_oc, t_ex = _score_single_outcome(
                item=item,
                ranked_media_ids=ranked_t,
                scores=scores_t,
                total_ms=txt_comp.total_ms,
                top_hits=top_t,
                k=k,
            )
        else:
            ranked_t = [h.media_id for h in txt_bundle.hits]
            scores_t = [h.similarity_score for h in txt_bundle.hits]
            top_t = [
                {
                    "rank": h.rank,
                    "media_id": h.media_id,
                    "filename": h.original_filename,
                    "final_score": h.similarity_score,
                    "relevant": h.media_id in rel_set,
                }
                for h in txt_bundle.hits
            ]
            t_oc, t_ex = _score_single_outcome(
                item=item,
                ranked_media_ids=ranked_t,
                scores=scores_t,
                total_ms=txt_bundle.total_ms,
                top_hits=top_t,
                k=k,
            )
        t_ex.update(
            {
                "has_reference": bool(item.reference_media_id),
                "has_spatial": False,
                "has_hard_neg": bool(item.hard_negative_media_ids),
            }
        )
        strategy_outcomes["text_only"].append(t_oc)
        strategy_extras["text_only"].append(t_ex)
        query_row["strategies"]["text_only"] = {
            "first_relevant_rank": t_oc.first_relevant_rank,
            "mrr": t_oc.reciprocal_rank_at_k,
            "top1_similarity": t_oc.top1_similarity,
        }

        # 2. Image-only baseline (for queries with a reference media or region)
        if item.reference_media_id is not None:
            img_bundle = comp_service.search_image_plus_text(
                media_id=item.reference_media_id,
                target_text=None,
                strategy="weighted_embedding",
                retrieval_domain="image",
                image_weight=1.0,
                text_weight=0.0,
                image_index_id=image_index_id,
                top_k=k,
                exclude_reference_media=item.exclude_reference_media,
                allow_stale=allow_stale,
                exact_candidate_scan=True,
            )
            i_oc, i_ex = _bundle_to_outcome(item, img_bundle, k)
            i_ex.update(
                {
                    "has_reference": True,
                    "has_spatial": False,
                    "has_hard_neg": bool(item.hard_negative_media_ids),
                }
            )
            strategy_outcomes["image_only"].append(i_oc)
            strategy_extras["image_only"].append(i_ex)
            query_row["strategies"]["image_only"] = {
                "first_relevant_rank": i_oc.first_relevant_rank,
                "mrr": i_oc.reciprocal_rank_at_k,
                "top1_similarity": i_oc.top1_similarity,
            }

            # 3. Weighted embedding fusion
            wf_bundle = comp_service.search_image_plus_text(
                media_id=item.reference_media_id,
                target_text=item.target_text or item.query,
                strategy="weighted_embedding",
                retrieval_domain="image",
                image_weight=fixed_alpha,
                text_weight=fixed_beta,
                positive_concepts=item.positive_concepts,
                negative_concepts=item.negative_concepts,
                image_index_id=image_index_id,
                region_index_id=region_index_id,
                top_k=k,
                exclude_reference_media=item.exclude_reference_media,
                allow_stale=allow_stale,
                exact_candidate_scan=True,
            )
            wf_oc, wf_ex = _bundle_to_outcome(item, wf_bundle, k)
            wf_ex.update(
                {
                    "has_reference": True,
                    "has_spatial": False,
                    "has_hard_neg": bool(item.hard_negative_media_ids),
                }
            )
            strategy_outcomes["weighted_embedding"].append(wf_oc)
            strategy_extras["weighted_embedding"].append(wf_ex)
            query_row["strategies"]["weighted_embedding"] = {
                "first_relevant_rank": wf_oc.first_relevant_rank,
                "mrr": wf_oc.reciprocal_rank_at_k,
                "top1_similarity": wf_oc.top1_similarity,
            }

            # 4. Experimental Text-difference composition (when source_description provided)
            if item.source_description and (item.target_text or item.query):
                td_bundle = comp_service.search_image_plus_text(
                    media_id=item.reference_media_id,
                    target_text=item.target_text or item.query,
                    source_description=item.source_description,
                    strategy="text_difference",
                    retrieval_domain="image",
                    text_diff_lambda=fixed_text_diff_lambda,
                    image_index_id=image_index_id,
                    top_k=k,
                    exclude_reference_media=item.exclude_reference_media,
                    allow_stale=allow_stale,
                    exact_candidate_scan=True,
                )
                td_oc, td_ex = _bundle_to_outcome(item, td_bundle, k)
                td_ex.update(
                    {
                        "has_reference": True,
                        "has_spatial": False,
                        "has_hard_neg": bool(item.hard_negative_media_ids),
                    }
                )
                strategy_outcomes["text_difference"].append(td_oc)
                strategy_extras["text_difference"].append(td_ex)
                query_row["strategies"]["text_difference"] = {
                    "first_relevant_rank": td_oc.first_relevant_rank,
                    "mrr": td_oc.reciprocal_rank_at_k,
                    "top1_similarity": td_oc.top1_similarity,
                }

        # 5. Context-aware Global + Region + Concepts (no spatial constraint boost)
        if item.reference_media_id is not None:
            ctx_bundle = comp_service.search_image_plus_text(
                media_id=item.reference_media_id,
                target_text=item.target_text or item.query,
                strategy="weighted_embedding",
                retrieval_domain="context",
                image_weight=fixed_alpha,
                text_weight=fixed_beta,
                positive_concepts=item.positive_concepts,
                negative_concepts=item.negative_concepts,
                image_index_id=image_index_id,
                region_index_id=region_index_id,
                top_k=k,
                exclude_reference_media=item.exclude_reference_media,
                allow_stale=allow_stale,
                exact_candidate_scan=True,
            )
        else:
            ctx_bundle = comp_service.search_concepts(
                query=item.target_text or item.query,
                positive_concepts=item.positive_concepts,
                negative_concepts=item.negative_concepts,
                retrieval_domain="context",
                image_index_id=image_index_id,
                region_index_id=region_index_id,
                top_k=k,
                allow_stale=allow_stale,
                exact_candidate_scan=True,
            )
        ctx_oc, ctx_ex = _bundle_to_outcome(item, ctx_bundle, k)
        ctx_ex.update(
            {
                "has_reference": bool(item.reference_media_id),
                "has_spatial": False,
                "has_hard_neg": bool(item.hard_negative_media_ids),
            }
        )
        strategy_outcomes["context_aware"].append(ctx_oc)
        strategy_extras["context_aware"].append(ctx_ex)
        query_row["strategies"]["context_aware"] = {
            "first_relevant_rank": ctx_oc.first_relevant_rank,
            "mrr": ctx_oc.reciprocal_rank_at_k,
            "top1_similarity": ctx_oc.top1_similarity,
        }

        # 6. Spatial-constrained context-aware retrieval (explicit or deterministic parsed)
        if item.reference_media_id is not None:
            sp_bundle = comp_service.search_image_plus_text(
                media_id=item.reference_media_id,
                target_text=item.target_text or item.query,
                strategy="weighted_embedding",
                retrieval_domain="context",
                image_weight=fixed_alpha,
                text_weight=fixed_beta,
                positive_concepts=item.positive_concepts,
                negative_concepts=item.negative_concepts,
                spatial_constraints=item.spatial_constraints,
                image_index_id=image_index_id,
                region_index_id=region_index_id,
                top_k=k,
                exclude_reference_media=item.exclude_reference_media,
                allow_stale=allow_stale,
                exact_candidate_scan=True,
            )
        else:
            sp_bundle = comp_service.search_spatial(
                query=item.target_text or item.query,
                constraints=item.spatial_constraints,
                auto_parse_query=True,
                positive_concepts=item.positive_concepts,
                negative_concepts=item.negative_concepts,
                retrieval_domain="context",
                image_index_id=image_index_id,
                region_index_id=region_index_id,
                top_k=k,
                allow_stale=allow_stale,
                exact_candidate_scan=True,
            )
        sp_oc, sp_ex = _bundle_to_outcome(item, sp_bundle, k)
        sp_ex.update(
            {
                "has_reference": bool(item.reference_media_id),
                "has_spatial": bool(sp_bundle.spatial_constraints_count > 0),
                "has_hard_neg": bool(item.hard_negative_media_ids),
            }
        )
        strategy_outcomes["spatial_context"].append(sp_oc)
        strategy_extras["spatial_context"].append(sp_ex)
        query_row["strategies"]["spatial_context"] = {
            "first_relevant_rank": sp_oc.first_relevant_rank,
            "mrr": sp_oc.reciprocal_rank_at_k,
            "top1_similarity": sp_oc.top1_similarity,
            "spatial_constraints_count": sp_bundle.spatial_constraints_count,
            "parsed_spatial_query": sp_bundle.parsed_spatial_query,
            "top1_spatial_satisfied": sp_ex["top1_spatial_satisfied"],
        }

        per_query_comparison.append(query_row)

    strategy_summaries: dict[str, Any] = {}
    for strat_name, ocs in strategy_outcomes.items():
        strategy_summaries[strat_name] = _summarize_strategy(
            strat_name,
            ocs,
            strategy_extras[strat_name],
            k=k,
        )

    return {
        "evaluation_type": "compositional_multimodal_offline",
        "cutoff_k": k,
        "fixed_weights": {
            "alpha": fixed_alpha,
            "beta": fixed_beta,
            "text_diff_lambda": fixed_text_diff_lambda,
            "tuned_on_test_set": False,
        },
        "total_queries": len(queries),
        "strategy_reports": strategy_summaries,
        "per_query_comparison": per_query_comparison,
        "future_standard_benchmarks": {
            "CIRR": "Compositional Image Retrieval on Real-life images with hard subset negatives",
            "FashionIQ": (
                "Interactive fashion image-plus-relative-caption retrieval (dress/shirt/toptee)"
            ),
            "note": "Documented for larger external evaluation; not downloaded automatically.",
        },
    }
