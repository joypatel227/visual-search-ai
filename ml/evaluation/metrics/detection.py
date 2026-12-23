"""Object detection evaluation extensions: AP@0.50, AP@0.75, ignore regions & mAP."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ml.detection.boxes import compute_iou
from pipelines.indexing.object_eval import (
    GroundTruthBox,
    PredictedBox,
    _evaluate_class_at_iou,
)


@dataclass(frozen=True)
class ExtendedGroundTruthBox(GroundTruthBox):
    """Ground-truth box supporting optional COCO `is_crowd`/`ignore` exclusion flags."""

    ignore: bool = False


def evaluate_detection_extended(
    ground_truth: Sequence[ExtendedGroundTruthBox],
    predictions: Sequence[PredictedBox],
    *,
    ignore_iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, AP@0.50, AP@0.75, & mAP@0.50:0.95 handling ignore boxes.

    Note: Detector confidence reflects model logit softmax/sigmoid activation scores and is
    evaluated here uncalibrated rather than as statistical probability.
    """
    if not ground_truth:
        raise ValueError("Cannot evaluate detection metrics without ground-truth annotations.")

    active_gts = [g for g in ground_truth if not g.ignore]
    ignored_gts = [g for g in ground_truth if g.ignore]
    if not active_gts:
        raise ValueError("At least one non-ignored ground-truth box is required.")

    # Exclude predictions matched strongly to an ignored region of the same image & class
    filtered_preds: list[PredictedBox] = []
    if ignored_gts:
        ign_by_img_cls: dict[tuple[str, str], list[ExtendedGroundTruthBox]] = defaultdict(list)
        for ig in ignored_gts:
            ign_by_img_cls[(ig.image_id, ig.class_label.strip().lower())].append(ig)
        for p in predictions:
            cands = ign_by_img_cls.get((p.image_id, p.class_label.strip().lower()), ())
            if any(compute_iou(p.bbox_xyxy, ig.bbox_xyxy) >= ignore_iou_threshold for ig in cands):
                continue
            filtered_preds.append(p)
    else:
        filtered_preds = list(predictions)

    thresholds = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
    gt_by_cls: dict[str, list[GroundTruthBox]] = defaultdict(list)
    for g in active_gts:
        gt_by_cls[g.class_label.strip().lower()].append(
            GroundTruthBox(g.image_id, g.class_label, g.bbox_xyxy)
        )
    pred_by_cls: dict[str, list[PredictedBox]] = defaultdict(list)
    for p in filtered_preds:
        pred_by_cls[p.class_label.strip().lower()].append(p)

    all_classes = sorted(set(gt_by_cls.keys()) | set(pred_by_cls.keys()))
    per_class_50: dict[str, dict[str, Any]] = {}
    per_class_75: dict[str, dict[str, Any]] = {}
    ap_matrix: dict[float, list[float]] = {thr: [] for thr in thresholds}

    tp50 = fp50 = fn50 = 0
    for cls_name in all_classes:
        c_gt = gt_by_cls.get(cls_name, [])
        c_pr = pred_by_cls.get(cls_name, [])
        r50 = _evaluate_class_at_iou(c_gt, c_pr, 0.50)
        r75 = _evaluate_class_at_iou(c_gt, c_pr, 0.75)
        per_class_50[cls_name] = r50
        per_class_75[cls_name] = r75
        tp50 += int(r50["tp"])
        fp50 += int(r50["fp"])
        fn50 += int(r50["fn"])
        if cls_name in gt_by_cls:
            for thr in thresholds:
                res = (
                    r50
                    if thr == 0.50
                    else (r75 if thr == 0.75 else _evaluate_class_at_iou(c_gt, c_pr, thr))
                )
                if res["ap"] is not None:
                    ap_matrix[thr].append(float(res["ap"]))

    map50 = round(sum(ap_matrix[0.50]) / len(ap_matrix[0.50]), 6) if ap_matrix[0.50] else 0.0
    map75 = round(sum(ap_matrix[0.75]) / len(ap_matrix[0.75]), 6) if ap_matrix[0.75] else 0.0
    per_thr_maps = [sum(v) / len(v) for v in ap_matrix.values() if v]
    map_coco = round(sum(per_thr_maps) / len(per_thr_maps), 6) if per_thr_maps else 0.0

    prec50 = round(tp50 / float(tp50 + fp50), 6) if (tp50 + fp50) > 0 else 0.0
    rec50 = round(tp50 / float(tp50 + fn50), 6) if (tp50 + fn50) > 0 else 0.0
    f1_50 = round(2.0 * prec50 * rec50 / (prec50 + rec50), 6) if (prec50 + rec50) > 0.0 else 0.0

    return {
        "gt_box_count": len(active_gts),
        "ignored_gt_count": len(ignored_gts),
        "predicted_box_count": len(filtered_preds),
        "summary_at_iou_0_50": {
            "tp": tp50,
            "fp": fp50,
            "fn": fn50,
            "precision": prec50,
            "recall": rec50,
            "f1": f1_50,
            "mAP@0.50": map50,
        },
        "mAP@0.75": map75,
        "mAP@0.50:0.95": map_coco,
        "per_class_iou_0_50": per_class_50,
        "per_class_iou_0_75": per_class_75,
    }
