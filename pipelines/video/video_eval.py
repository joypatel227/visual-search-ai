"""Video semantic retrieval and temporal localization evaluation metrics and harness."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from backend.app.modules.video.search_service import VideoSearchService
from ml.video.temporal import compute_temporal_iou
from pipelines.indexing.retrieval_eval import (
    QueryEvaluationOutcome,
    aggregate_evaluation_outcomes,
    compute_query_metrics,
)

EvaluationDataOrigin = Literal["curated_local_videos", "synthetic_ffmpeg_fixture"]


@dataclass(frozen=True)
class TemporalGroundTruthSpan:
    """Verified ground-truth timestamp interval within a local video asset."""

    media_asset_id: str
    start_timestamp_ms: int
    end_timestamp_ms: int


@dataclass(frozen=True)
class VideoEvalQuery:
    """Labeled semantic video retrieval and temporal localization query."""

    query_id: str
    query_text: str
    relevant_media_ids: tuple[str, ...]
    relevant_spans: tuple[TemporalGroundTruthSpan, ...] = field(default_factory=tuple)
    category: str = "general"


@dataclass(frozen=True)
class TemporalQueryOutcome:
    """Per-query temporal localization accuracy across tIoU thresholds and boundary MAE."""

    query_id: str
    max_tiou: float
    hit_tiou_0_3: float
    hit_tiou_0_5: float
    hit_tiou_0_7: float
    boundary_mae_ms: float | None


@dataclass(frozen=True)
class VideoStrategyEvaluation:
    """Aggregated video-ranking and temporal-localization scorecard for one strategy."""

    strategy_name: str
    search_domain: str
    score_aggregation: str
    k: int
    evaluation_data_origin: EvaluationDataOrigin
    query_count: int
    video_ranking_metrics: dict[str, Any]
    temporal_localization_metrics: dict[str, Any]
    mean_latency_ms: float
    per_query: list[dict[str, Any]]


def compute_boundary_mae_ms(
    pred_start_ms: int,
    pred_end_ms: int,
    gt_start_ms: int,
    gt_end_ms: int,
) -> float:
    """Compute Mean Absolute Error across start and end timestamps in milliseconds."""
    return float(
        (abs(int(pred_start_ms) - int(gt_start_ms)) + abs(int(pred_end_ms) - int(gt_end_ms))) / 2.0
    )


def evaluate_temporal_localization(
    predicted_spans: Sequence[tuple[str, int, int]],
    ground_truth_spans: Sequence[TemporalGroundTruthSpan],
    *,
    query_id: str,
    k: int = 10,
) -> TemporalQueryOutcome:
    """Evaluate predicted (media_id, start_ms, end_ms) spans against GT annotations."""
    if not ground_truth_spans:
        return TemporalQueryOutcome(
            query_id=query_id,
            max_tiou=0.0,
            hit_tiou_0_3=0.0,
            hit_tiou_0_5=0.0,
            hit_tiou_0_7=0.0,
            boundary_mae_ms=None,
        )

    top_preds = list(predicted_spans[: max(1, k)])
    best_iou = 0.0
    best_mae: float | None = None

    for pred_media, p_start, p_end in top_preds:
        for gt in ground_truth_spans:
            if pred_media != gt.media_asset_id:
                continue
            iou = compute_temporal_iou(p_start, p_end, gt.start_timestamp_ms, gt.end_timestamp_ms)
            mae = compute_boundary_mae_ms(
                p_start, p_end, gt.start_timestamp_ms, gt.end_timestamp_ms
            )
            if iou > best_iou or (iou == best_iou and (best_mae is None or mae < best_mae)):
                best_iou = iou
                best_mae = mae

    return TemporalQueryOutcome(
        query_id=query_id,
        max_tiou=float(best_iou),
        hit_tiou_0_3=1.0 if best_iou >= 0.3 else 0.0,
        hit_tiou_0_5=1.0 if best_iou >= 0.5 else 0.0,
        hit_tiou_0_7=1.0 if best_iou >= 0.7 else 0.0,
        boundary_mae_ms=best_mae,
    )


def evaluate_video_search_strategies(
    search_service: VideoSearchService,
    eval_queries: Sequence[VideoEvalQuery],
    *,
    evaluation_data_origin: EvaluationDataOrigin,
    k: int = 10,
    frame_index_id: str | None = None,
    segment_index_id: str | None = None,
    strategies: Sequence[tuple[str, str, str] | tuple[str, str, str, float | None]] | None = None,
    output_json_path: Path | None = None,
) -> dict[str, Any]:
    """Compare frame-level, pooled-segment, and combined video search strategies on disk."""
    active_strategies = list(
        strategies
        or [
            ("frame_max", "video_frame", "max_frame", None),
            ("frame_top_k_mean", "video_frame", "top_k_mean", None),
            ("frame_mean", "video_frame", "mean_frame", None),
            ("segment_mean_pool", "video_segment", "segment", None),
            ("combined_frame_segment", "combined", "combined", None),
            ("frame_max_min_score_0_24", "video_frame", "max_frame", 0.24),
        ]
    )

    reports: list[dict[str, Any]] = []
    for entry in active_strategies:
        if len(entry) == 4:
            strategy_name, search_domain, score_aggregation, strat_min_score = entry
        else:
            strategy_name, search_domain, score_aggregation = entry
            strat_min_score = None
        ranking_outcomes: list[QueryEvaluationOutcome] = []
        temporal_outcomes: list[TemporalQueryOutcome] = []
        latencies: list[float] = []
        per_query_rows: list[dict[str, Any]] = []

        for q in eval_queries:
            bundle = search_service.search_by_text(
                q.query_text,
                frame_index_id=frame_index_id,
                segment_index_id=segment_index_id,
                search_domain=search_domain,
                score_aggregation=score_aggregation,
                min_score=strat_min_score,
                top_k=k,
            )
            latencies.append(float(bundle.total_ms))
            ranked_media = [vh.asset.id for vh in bundle.video_hits]
            hit_scores = [float(vh.similarity_score) for vh in bundle.video_hits]
            qm = compute_query_metrics(ranked_media, set(q.relevant_media_ids), k)
            ranking_outcomes.append(
                QueryEvaluationOutcome(
                    query_id=q.query_id,
                    query=q.query_text,
                    category=q.category,
                    has_relevant_targets=bool(qm["has_relevant_targets"]),
                    relevant_count=int(qm["relevant_count"]),
                    returned_count=len(ranked_media),
                    hits_in_top_k=int(qm["hits_in_top_k"]),
                    hit_rate_at_k=qm["hit_rate_at_k"],
                    precision_at_k=qm["precision_at_k"],
                    recall_at_k=qm["recall_at_k"],
                    reciprocal_rank_at_k=qm["reciprocal_rank_at_k"],
                    ndcg_at_k=qm["ndcg_at_k"],
                    first_relevant_rank=qm["first_relevant_rank"],
                    top1_similarity=hit_scores[0] if hit_scores else None,
                    mean_similarity=(sum(hit_scores) / len(hit_scores) if hit_scores else None),
                    total_ms=float(bundle.total_ms),
                    top_hits=[
                        {
                            "media_id": vh.asset.id,
                            "score": round(float(vh.similarity_score), 6),
                        }
                        for vh in bundle.video_hits[:5]
                    ],
                )
            )

            # Prefer localized frame-grouped intervals; fall back to segment intervals.
            if bundle.interval_hits:
                pred_spans = [
                    (iv.media_asset_id, iv.start_timestamp_ms, iv.end_timestamp_ms)
                    for iv in bundle.interval_hits
                ]
            elif bundle.segment_hits:
                pred_spans = [
                    (sh.asset.id, sh.segment.start_timestamp_ms, sh.segment.end_timestamp_ms)
                    for sh in bundle.segment_hits
                ]
            else:
                pred_spans = []

            tq = evaluate_temporal_localization(
                pred_spans,
                q.relevant_spans,
                query_id=q.query_id,
                k=k,
            )
            temporal_outcomes.append(tq)
            per_query_rows.append(
                {
                    "query_id": q.query_id,
                    "query_text": q.query_text,
                    "category": q.category,
                    "top_video_ids": ranked_media[:5],
                    "hit_at_k": qm["hit_rate_at_k"],
                    "mrr": qm["reciprocal_rank_at_k"],
                    "ndcg": qm["ndcg_at_k"],
                    "max_tiou": round(tq.max_tiou, 4),
                    "hit_tiou_0_3": tq.hit_tiou_0_3,
                    "hit_tiou_0_5": tq.hit_tiou_0_5,
                    "hit_tiou_0_7": tq.hit_tiou_0_7,
                    "boundary_mae_ms": (
                        round(tq.boundary_mae_ms, 2) if tq.boundary_mae_ms is not None else None
                    ),
                    "latency_ms": round(bundle.total_ms, 3),
                }
            )

        agg_rank = aggregate_evaluation_outcomes(
            ranking_outcomes,
            k=k,
            metadata={"evaluation_data_origin": evaluation_data_origin},
        )
        n_q = max(1, len(temporal_outcomes))
        valid_maes = [
            t.boundary_mae_ms
            for t in temporal_outcomes
            if t.boundary_mae_ms is not None and math.isfinite(t.boundary_mae_ms)
        ]
        temp_summary = {
            f"recall_at_{k}_tiou_0_3": round(
                sum(t.hit_tiou_0_3 for t in temporal_outcomes) / n_q, 4
            ),
            f"recall_at_{k}_tiou_0_5": round(
                sum(t.hit_tiou_0_5 for t in temporal_outcomes) / n_q, 4
            ),
            f"recall_at_{k}_tiou_0_7": round(
                sum(t.hit_tiou_0_7 for t in temporal_outcomes) / n_q, 4
            ),
            "mean_max_tiou": round(sum(t.max_tiou for t in temporal_outcomes) / n_q, 4),
            "mean_boundary_mae_ms": (
                round(sum(valid_maes) / len(valid_maes), 2) if valid_maes else None
            ),
        }
        reports.append(
            {
                "strategy_name": strategy_name,
                "search_domain": search_domain,
                "score_aggregation": score_aggregation,
                "k": k,
                "evaluation_data_origin": evaluation_data_origin,
                "query_count": len(eval_queries),
                "video_ranking_metrics": agg_rank["metrics_positive_queries"],
                "temporal_localization_metrics": temp_summary,
                "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 3),
                "per_query": per_query_rows,
            }
        )

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "evaluation_data_origin": evaluation_data_origin,
        "non_synthetic_note": (
            "Real curated local video collection evaluated."
            if evaluation_data_origin == "curated_local_videos"
            else "Synthetic FFmpeg fixtures only — software/localization consistency verified, "
            "not real-world semantic accuracy."
        ),
        "strategies": reports,
    }
    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
