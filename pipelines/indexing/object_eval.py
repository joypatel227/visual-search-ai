"""Object detection mAP/F1 metrics and Global-vs-Region retrieval evaluation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from backend.app.modules.search.search_service import (
    ObjectSearchFilterParams,
    SemanticSearchService,
)
from ml.detection.boxes import compute_iou
from pipelines.indexing.retrieval_eval import (
    QueryEvaluationOutcome,
    aggregate_evaluation_outcomes,
    compute_query_metrics,
)


@dataclass(frozen=True)
class GroundTruthBox:
    """Verified ground-truth object bounding box in canonical original image pixels."""

    image_id: str
    class_label: str
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class PredictedBox:
    """Predicted detector bounding box with confidence in canonical image pixels."""

    image_id: str
    class_label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


def _compute_continuous_ap(recalls: list[float], precisions: list[float]) -> float:
    """Compute exact area under the monotonically interpolated precision-recall curve."""
    if not recalls or not precisions:
        return 0.0
    mrec = [0.0, *recalls, 1.0]
    mpre = [0.0, *precisions, 0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return float(ap)


def _evaluate_class_at_iou(
    gt_boxes: Sequence[GroundTruthBox],
    pred_boxes: Sequence[PredictedBox],
    iou_threshold: float,
) -> dict[str, Any]:
    """One-to-one greedy matching descending by confidence for one class at one IoU cutoff."""
    gt_by_image: dict[str, list[GroundTruthBox]] = defaultdict(list)
    for g in gt_boxes:
        gt_by_image[g.image_id].append(g)

    matched_flags: dict[str, list[bool]] = {
        img_id: [False] * len(boxes) for img_id, boxes in gt_by_image.items()
    }
    sorted_preds = sorted(
        pred_boxes,
        key=lambda p: (-p.confidence, p.image_id, p.bbox_xyxy),
    )

    tp_series: list[int] = []
    fp_series: list[int] = []
    tp_total = 0
    fp_total = 0

    for pred in sorted_preds:
        candidates = gt_by_image.get(pred.image_id, [])
        flags = matched_flags.get(pred.image_id, [])
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(candidates):
            if flags[idx]:
                continue
            iou = compute_iou(pred.bbox_xyxy, gt.bbox_xyxy)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            flags[best_idx] = True
            tp_total += 1
            tp_series.append(1)
            fp_series.append(0)
        else:
            fp_total += 1
            tp_series.append(0)
            fp_series.append(1)

    num_gt = len(gt_boxes)
    if num_gt == 0:
        return {
            "num_gt": 0,
            "num_pred": len(sorted_preds),
            "tp": 0,
            "fp": fp_total,
            "fn": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "ap": None,
        }

    cum_tp = 0
    cum_fp = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for t_val, f_val in zip(tp_series, fp_series, strict=True):
        cum_tp += t_val
        cum_fp += f_val
        recalls.append(cum_tp / float(num_gt))
        precisions.append(cum_tp / float(cum_tp + cum_fp))

    ap = _compute_continuous_ap(recalls, precisions)
    fn_total = num_gt - tp_total
    prec = tp_total / float(tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    rec = tp_total / float(num_gt)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "num_gt": num_gt,
        "num_pred": len(sorted_preds),
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "ap": round(ap, 6),
    }


def evaluate_object_detection(
    ground_truth: Sequence[GroundTruthBox],
    predictions: Sequence[PredictedBox],
    *,
    iou_thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute per-class Precision, Recall, F1, AP@0.50, mAP@0.50, and mAP@0.50:0.95."""
    if not ground_truth:
        raise ValueError("Cannot compute object detection mAP without ground-truth annotations.")

    thresholds = (
        tuple(round(float(t), 2) for t in iou_thresholds)
        if iou_thresholds is not None
        else tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
    )

    gt_by_cls: dict[str, list[GroundTruthBox]] = defaultdict(list)
    for gt in ground_truth:
        gt_by_cls[gt.class_label.strip().lower()].append(gt)

    pred_by_cls: dict[str, list[PredictedBox]] = defaultdict(list)
    for pr in predictions:
        pred_by_cls[pr.class_label.strip().lower()].append(pr)

    all_classes = sorted(set(gt_by_cls.keys()) | set(pred_by_cls.keys()))
    gt_classes = sorted(gt_by_cls.keys())

    per_class_at_50: dict[str, dict[str, Any]] = {}
    total_tp_50 = 0
    total_fp_50 = 0
    total_fn_50 = 0
    ap_matrix_by_iou: dict[float, list[float]] = {thr: [] for thr in thresholds}

    for cls_name in all_classes:
        cls_gts = gt_by_cls.get(cls_name, [])
        cls_preds = pred_by_cls.get(cls_name, [])
        res_50 = _evaluate_class_at_iou(cls_gts, cls_preds, 0.50)
        per_class_at_50[cls_name] = res_50
        total_tp_50 += int(res_50["tp"])
        total_fp_50 += int(res_50["fp"])
        total_fn_50 += int(res_50["fn"])

        if cls_name in gt_by_cls:
            for thr in thresholds:
                thr_res = res_50 if thr == 0.50 else _evaluate_class_at_iou(cls_gts, cls_preds, thr)
                if thr_res["ap"] is not None:
                    ap_matrix_by_iou[thr].append(float(thr_res["ap"]))

    map_50_vals = ap_matrix_by_iou.get(0.50, [])
    map_50 = round(sum(map_50_vals) / len(map_50_vals), 6) if map_50_vals else 0.0

    per_iou_maps = [sum(vals) / len(vals) for vals in ap_matrix_by_iou.values() if len(vals) > 0]
    map_50_95 = round(sum(per_iou_maps) / len(per_iou_maps), 6) if per_iou_maps else 0.0

    micro_prec = (
        round(total_tp_50 / float(total_tp_50 + total_fp_50), 6)
        if (total_tp_50 + total_fp_50) > 0
        else 0.0
    )
    micro_rec = (
        round(total_tp_50 / float(total_tp_50 + total_fn_50), 6)
        if (total_tp_50 + total_fn_50) > 0
        else 0.0
    )
    micro_f1 = (
        round(2.0 * micro_prec * micro_rec / (micro_prec + micro_rec), 6)
        if (micro_prec + micro_rec) > 0.0
        else 0.0
    )

    return {
        "image_count": len({g.image_id for g in ground_truth} | {p.image_id for p in predictions}),
        "gt_box_count": len(ground_truth),
        "predicted_box_count": len(predictions),
        "evaluated_gt_classes": gt_classes,
        "iou_thresholds": list(thresholds),
        "summary_at_iou_0_50": {
            "tp": total_tp_50,
            "fp": total_fp_50,
            "fn": total_fn_50,
            "micro_precision": micro_prec,
            "micro_recall": micro_rec,
            "micro_f1": micro_f1,
            "mAP@0.50": map_50,
        },
        "mAP@0.50:0.95": map_50_95,
        "per_class_iou_0_50": per_class_at_50,
    }


@dataclass(frozen=True)
class ObjectEvaluationQuery:
    """Query spec for evaluating region retrieval and Global-vs-Region parent retrieval."""

    query_id: str
    query: str
    category: str = "general"
    relevant_media_ids: tuple[str, ...] = field(default_factory=tuple)
    relevant_region_ids: tuple[str, ...] = field(default_factory=tuple)
    class_label: str | None = None


def evaluate_region_and_global_retrieval(
    search_service: SemanticSearchService,
    queries: Sequence[ObjectEvaluationQuery],
    *,
    region_index_id: str | None = None,
    image_index_id: str | None = None,
    k: int = 5,
    allow_stale: bool = False,
) -> dict[str, Any]:
    """Compare global image retrieval vs grouped region retrieval on the identical query set."""
    region_only_outcomes: list[QueryEvaluationOutcome] = []
    region_grouped_outcomes: list[QueryEvaluationOutcome] = []
    global_outcomes: list[QueryEvaluationOutcome] = []
    per_query_deltas: list[dict[str, Any]] = []

    for item in queries:
        flt = ObjectSearchFilterParams(class_label=item.class_label) if item.class_label else None

        # 1. Ungrouped region retrieval evaluated against relevant_region_ids (if supplied)
        reg_raw = search_service.search_objects_by_text(
            query=item.query,
            index_id=region_index_id,
            top_k=k,
            group_by_parent_image=False,
            filters=flt,
            allow_stale=allow_stale,
        )
        reg_ranked_ids = [h.region_id for h in reg_raw.region_hits]
        reg_scores = [h.similarity_score for h in reg_raw.region_hits]
        rel_reg_set = set(item.relevant_region_ids)
        if item.relevant_region_ids or not item.relevant_media_ids:
            rm = compute_query_metrics(reg_ranked_ids, rel_reg_set, k)
            region_only_outcomes.append(
                QueryEvaluationOutcome(
                    query_id=item.query_id,
                    query=item.query,
                    category=item.category,
                    has_relevant_targets=bool(rm["has_relevant_targets"]),
                    relevant_count=int(rm["relevant_count"]),
                    returned_count=len(reg_raw.region_hits),
                    hits_in_top_k=int(rm["hits_in_top_k"]),
                    hit_rate_at_k=rm["hit_rate_at_k"],
                    precision_at_k=rm["precision_at_k"],
                    recall_at_k=rm["recall_at_k"],
                    reciprocal_rank_at_k=rm["reciprocal_rank_at_k"],
                    ndcg_at_k=rm["ndcg_at_k"],
                    first_relevant_rank=rm["first_relevant_rank"],
                    top1_similarity=round(reg_scores[0], 6) if reg_scores else None,
                    mean_similarity=(
                        round(sum(reg_scores) / len(reg_scores), 6) if reg_scores else None
                    ),
                    total_ms=reg_raw.total_ms,
                    top_hits=[
                        {
                            "rank": h.rank,
                            "region_id": h.region_id,
                            "parent_media_id": h.parent_media_id,
                            "class_label": h.class_label,
                            "score": h.similarity_score,
                            "relevant": h.region_id in rel_reg_set,
                        }
                        for h in reg_raw.region_hits
                    ],
                )
            )

        # 2. Parent-grouped region retrieval evaluated against relevant_media_ids
        reg_grp = search_service.search_objects_by_text(
            query=item.query,
            index_id=region_index_id,
            top_k=k,
            group_by_parent_image=True,
            filters=flt,
            allow_stale=allow_stale,
        )
        grp_media_ids = [g.parent_media_id for g in reg_grp.grouped_hits]
        grp_scores = [g.max_similarity_score for g in reg_grp.grouped_hits]
        rel_media_set = set(item.relevant_media_ids)
        gm_reg = compute_query_metrics(grp_media_ids, rel_media_set, k)
        region_grouped_outcomes.append(
            QueryEvaluationOutcome(
                query_id=item.query_id,
                query=item.query,
                category=item.category,
                has_relevant_targets=bool(gm_reg["has_relevant_targets"]),
                relevant_count=int(gm_reg["relevant_count"]),
                returned_count=len(reg_grp.grouped_hits),
                hits_in_top_k=int(gm_reg["hits_in_top_k"]),
                hit_rate_at_k=gm_reg["hit_rate_at_k"],
                precision_at_k=gm_reg["precision_at_k"],
                recall_at_k=gm_reg["recall_at_k"],
                reciprocal_rank_at_k=gm_reg["reciprocal_rank_at_k"],
                ndcg_at_k=gm_reg["ndcg_at_k"],
                first_relevant_rank=gm_reg["first_relevant_rank"],
                top1_similarity=round(grp_scores[0], 6) if grp_scores else None,
                mean_similarity=(
                    round(sum(grp_scores) / len(grp_scores), 6) if grp_scores else None
                ),
                total_ms=reg_grp.total_ms,
                top_hits=[
                    {
                        "rank": g.rank,
                        "media_id": g.parent_media_id,
                        "filename": g.original_filename,
                        "best_label": g.best_region.class_label,
                        "score": g.max_similarity_score,
                        "relevant": g.parent_media_id in rel_media_set,
                    }
                    for g in reg_grp.grouped_hits
                ],
            )
        )

        # 3. Global image retrieval if image_index_id or global index exists
        if image_index_id is not None:
            glob = search_service.search_by_text(
                query=item.query,
                index_id=image_index_id,
                top_k=k,
                allow_stale=allow_stale,
            )
            glob_ids = [h.media_id for h in glob.hits]
            glob_scores = [h.similarity_score for h in glob.hits]
            gm_glob = compute_query_metrics(glob_ids, rel_media_set, k)
            global_outcomes.append(
                QueryEvaluationOutcome(
                    query_id=item.query_id,
                    query=item.query,
                    category=item.category,
                    has_relevant_targets=bool(gm_glob["has_relevant_targets"]),
                    relevant_count=int(gm_glob["relevant_count"]),
                    returned_count=len(glob.hits),
                    hits_in_top_k=int(gm_glob["hits_in_top_k"]),
                    hit_rate_at_k=gm_glob["hit_rate_at_k"],
                    precision_at_k=gm_glob["precision_at_k"],
                    recall_at_k=gm_glob["recall_at_k"],
                    reciprocal_rank_at_k=gm_glob["reciprocal_rank_at_k"],
                    ndcg_at_k=gm_glob["ndcg_at_k"],
                    first_relevant_rank=gm_glob["first_relevant_rank"],
                    top1_similarity=round(glob_scores[0], 6) if glob_scores else None,
                    mean_similarity=(
                        round(sum(glob_scores) / len(glob_scores), 6) if glob_scores else None
                    ),
                    total_ms=glob.total_ms,
                    top_hits=[
                        {
                            "rank": h.rank,
                            "media_id": h.media_id,
                            "filename": h.original_filename,
                            "score": h.similarity_score,
                            "relevant": h.media_id in rel_media_set,
                        }
                        for h in glob.hits
                    ],
                )
            )
            if rel_media_set:
                reg_mrr = float(gm_reg["reciprocal_rank_at_k"] or 0.0)
                glob_mrr = float(gm_glob["reciprocal_rank_at_k"] or 0.0)
                outcome_tag = (
                    "improved"
                    if reg_mrr > glob_mrr
                    else ("regressed" if reg_mrr < glob_mrr else "tied")
                )
                per_query_deltas.append(
                    {
                        "query_id": item.query_id,
                        "query": item.query,
                        "category": item.category,
                        "region_first_rank": gm_reg["first_relevant_rank"],
                        "global_first_rank": gm_glob["first_relevant_rank"],
                        "region_mrr": round(reg_mrr, 6),
                        "global_mrr": round(glob_mrr, 6),
                        "mrr_delta": round(reg_mrr - glob_mrr, 6),
                        "comparison": outcome_tag,
                    }
                )

    result: dict[str, Any] = {
        "cutoff_k": k,
        "region_grouped_parent_report": aggregate_evaluation_outcomes(
            region_grouped_outcomes,
            k=k,
            metadata={"mode": "region_grouped_by_parent_image", "cutoff_k": k},
        ),
    }
    if region_only_outcomes:
        result["region_box_level_report"] = aggregate_evaluation_outcomes(
            region_only_outcomes,
            k=k,
            metadata={"mode": "region_box_level", "cutoff_k": k},
        )
    if global_outcomes:
        global_report = aggregate_evaluation_outcomes(
            global_outcomes,
            k=k,
            metadata={"mode": "global_whole_image", "cutoff_k": k},
        )
        result["global_image_report"] = global_report
        reg_m = result["region_grouped_parent_report"]["metrics_positive_queries"]
        glo_m = global_report["metrics_positive_queries"]
        result["comparison_region_vs_global"] = {
            f"hit_rate@{k}_delta": round(
                float(reg_m.get(f"hit_rate@{k}") or 0.0) - float(glo_m.get(f"hit_rate@{k}") or 0.0),
                6,
            ),
            f"precision@{k}_delta": round(
                float(reg_m.get(f"precision@{k}") or 0.0)
                - float(glo_m.get(f"precision@{k}") or 0.0),
                6,
            ),
            f"recall@{k}_delta": round(
                float(reg_m.get(f"recall@{k}") or 0.0) - float(glo_m.get(f"recall@{k}") or 0.0),
                6,
            ),
            f"mrr@{k}_delta": round(
                float(reg_m.get(f"mrr@{k}") or 0.0) - float(glo_m.get(f"mrr@{k}") or 0.0),
                6,
            ),
            f"ndcg@{k}_delta": round(
                float(reg_m.get(f"ndcg@{k}") or 0.0) - float(glo_m.get(f"ndcg@{k}") or 0.0),
                6,
            ),
            "improved_count": sum(1 for d in per_query_deltas if d["comparison"] == "improved"),
            "tied_count": sum(1 for d in per_query_deltas if d["comparison"] == "tied"),
            "regressed_count": sum(1 for d in per_query_deltas if d["comparison"] == "regressed"),
            "per_query": per_query_deltas,
        }
    return result
