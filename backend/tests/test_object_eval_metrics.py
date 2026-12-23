"""Unit tests for object detection mAP/F1 and Global-vs-Region retrieval evaluation."""

from __future__ import annotations

import pytest

from pipelines.indexing.object_eval import (
    GroundTruthBox,
    PredictedBox,
    evaluate_object_detection,
)


def test_detection_evaluation_one_to_one_matching_and_map() -> None:
    """Verify IoU greedy one-to-one matching, Precision/Recall/F1, AP@0.50, and mAP@0.50:0.95."""
    gts = [
        GroundTruthBox("img1", "person", (0.0, 0.0, 100.0, 100.0)),
        GroundTruthBox("img1", "cup", (120.0, 20.0, 160.0, 80.0)),
    ]
    # Duplicate second prediction on the exact same GT person box must count as FP, not double-TP!
    preds = [
        PredictedBox("img1", "person", 0.95, (0.0, 0.0, 100.0, 100.0)),  # Exact IoU=1.0 -> TP
        PredictedBox("img1", "person", 0.80, (2.0, 2.0, 98.0, 98.0)),  # Duplicate -> FP
        PredictedBox("img1", "cup", 0.90, (120.0, 20.0, 160.0, 80.0)),  # Exact IoU=1.0 -> TP
    ]

    report = evaluate_object_detection(gts, preds)
    assert report["gt_box_count"] == 2
    assert report["predicted_box_count"] == 3
    summary50 = report["summary_at_iou_0_50"]
    assert summary50["tp"] == 2
    assert summary50["fp"] == 1
    assert summary50["fn"] == 0
    assert summary50["micro_precision"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert summary50["micro_recall"] == pytest.approx(1.0, abs=1e-5)
    assert summary50["mAP@0.50"] == pytest.approx(1.0, abs=1e-5)
    assert report["mAP@0.50:0.95"] == pytest.approx(1.0, abs=1e-5)

    # Shifted box with IoU = 0.75 passes 0.50/0.75 but misses >= 0.80 thresholds cleanly
    shifted_gt = [GroundTruthBox("img1", "car", (0.0, 0.0, 100.0, 100.0))]
    # [0,0,75,100] inside [0,0,100,100] has intersection 7500 / union 10000 = IoU 0.75
    shifted_pred = [PredictedBox("img1", "car", 0.90, (0.0, 0.0, 75.0, 100.0))]
    shifted_res = evaluate_object_detection(shifted_gt, shifted_pred)
    assert shifted_res["summary_at_iou_0_50"]["mAP@0.50"] == pytest.approx(1.0, abs=1e-5)
    # Passes 0.50, 0.55, 0.60, 0.65, 0.70, 0.75 (6 out of 10 thresholds) -> 0.60
    assert shifted_res["mAP@0.50:0.95"] == pytest.approx(0.6, abs=1e-5)

    with pytest.raises(ValueError):
        evaluate_object_detection([], preds)
