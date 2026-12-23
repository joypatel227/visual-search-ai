"""Temporal video localization metrics extending Phase 07 start/end error decomposition."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ml.video.temporal import compute_temporal_iou


@dataclass(frozen=True)
class TemporalSpanAnnotation:
    """Verified ground-truth video segment timestamp interval."""

    media_asset_id: str
    start_timestamp_ms: int
    end_timestamp_ms: int


@dataclass(frozen=True)
class ExtendedTemporalOutcome:
    """Per-query temporal localization accuracy with start vs end boundary errors."""

    query_id: str
    max_tiou: float
    hit_tiou_0_3: float
    hit_tiou_0_5: float
    hit_tiou_0_7: float
    start_boundary_error_ms: float | None
    end_boundary_error_ms: float | None
    mean_boundary_error_ms: float | None


def evaluate_temporal_spans_extended(
    predicted_spans: Sequence[tuple[str, int, int]],
    ground_truth_spans: Sequence[TemporalSpanAnnotation],
    *,
    query_id: str,
    k: int = 10,
) -> ExtendedTemporalOutcome:
    """Evaluate top-K predicted spans against verified intervals cleanly."""
    if not ground_truth_spans:
        return ExtendedTemporalOutcome(
            query_id=query_id,
            max_tiou=0.0,
            hit_tiou_0_3=0.0,
            hit_tiou_0_5=0.0,
            hit_tiou_0_7=0.0,
            start_boundary_error_ms=None,
            end_boundary_error_ms=None,
            mean_boundary_error_ms=None,
        )

    best_iou = 0.0
    best_start_err: float | None = None
    best_end_err: float | None = None
    best_mean_err: float | None = None

    for pred_mid, ps, pe in list(predicted_spans[: max(1, k)]):
        for gt in ground_truth_spans:
            if pred_mid != gt.media_asset_id:
                continue
            iou = compute_temporal_iou(ps, pe, gt.start_timestamp_ms, gt.end_timestamp_ms)
            se = float(abs(int(ps) - int(gt.start_timestamp_ms)))
            ee = float(abs(int(pe) - int(gt.end_timestamp_ms)))
            me = 0.5 * (se + ee)
            if iou > best_iou or (
                iou == best_iou and (best_mean_err is None or me < best_mean_err)
            ):
                best_iou = iou
                best_start_err = se
                best_end_err = ee
                best_mean_err = me

    return ExtendedTemporalOutcome(
        query_id=query_id,
        max_tiou=round(float(best_iou), 6),
        hit_tiou_0_3=1.0 if best_iou >= 0.3 else 0.0,
        hit_tiou_0_5=1.0 if best_iou >= 0.5 else 0.0,
        hit_tiou_0_7=1.0 if best_iou >= 0.7 else 0.0,
        start_boundary_error_ms=best_start_err,
        end_boundary_error_ms=best_end_err,
        mean_boundary_error_ms=best_mean_err,
    )


def summarize_temporal_outcomes(outcomes: Sequence[ExtendedTemporalOutcome]) -> dict[str, Any]:
    """Aggregate temporal tIoU, threshold hits, and boundary MAEs."""
    if not outcomes:
        return {
            "query_count": 0,
            "mean_max_tiou": None,
            "recall_tiou_0_3": None,
            "recall_tiou_0_5": None,
            "recall_tiou_0_7": None,
            "start_boundary_mae_ms": None,
            "end_boundary_mae_ms": None,
            "mean_boundary_mae_ms": None,
        }
    n = float(len(outcomes))
    s_errs = [o.start_boundary_error_ms for o in outcomes if o.start_boundary_error_ms is not None]
    e_errs = [o.end_boundary_error_ms for o in outcomes if o.end_boundary_error_ms is not None]
    m_errs = [o.mean_boundary_error_ms for o in outcomes if o.mean_boundary_error_ms is not None]
    return {
        "query_count": len(outcomes),
        "mean_max_tiou": round(sum(o.max_tiou for o in outcomes) / n, 6),
        "recall_tiou_0_3": round(sum(o.hit_tiou_0_3 for o in outcomes) / n, 6),
        "recall_tiou_0_5": round(sum(o.hit_tiou_0_5 for o in outcomes) / n, 6),
        "recall_tiou_0_7": round(sum(o.hit_tiou_0_7 for o in outcomes) / n, 6),
        "start_boundary_mae_ms": (round(sum(s_errs) / len(s_errs), 2) if s_errs else None),
        "end_boundary_mae_ms": (round(sum(e_errs) / len(e_errs), 2) if e_errs else None),
        "mean_boundary_mae_ms": (round(sum(m_errs) / len(m_errs), 2) if m_errs else None),
    }
