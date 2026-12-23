"""Unit tests for Phase 07 video sampling, temporal math, pooling, tIoU, and safety."""

from __future__ import annotations

import numpy as np
import pytest

from ml.embeddings.math import l2_norm
from ml.video.ffmpeg import VideoValidationError, parse_rational_rate, validate_local_video_path
from ml.video.sampling import (
    VideoSamplingConfig,
    build_temporal_segments,
    compute_sampling_config_fingerprint,
    plan_uniform_timestamps_ms,
    validate_sampling_config,
)
from ml.video.temporal import (
    FrameScoreObservation,
    aggregate_video_scores,
    compute_temporal_iou,
    group_matching_frames_into_intervals,
    pool_frame_embeddings_mean,
    smooth_frame_scores,
)
from pipelines.video.video_eval import (
    TemporalGroundTruthSpan,
    compute_boundary_mae_ms,
    evaluate_temporal_localization,
)


def test_uniform_timestamp_planning_and_short_video_handling() -> None:
    """Uniform planner generates deterministic bounds-safe timestamps and handles short clips."""
    assert plan_uniform_timestamps_ms(10_000, interval_ms=2000, max_frames=10) == [
        0,
        2000,
        4000,
        6000,
        8000,
    ]
    assert plan_uniform_timestamps_ms(850, interval_ms=2000, max_frames=10) == [0]
    assert plan_uniform_timestamps_ms(20_000, interval_ms=2000, max_frames=3, start_ms=4000) == [
        4000,
        6000,
        8000,
    ]
    assert plan_uniform_timestamps_ms(5000, interval_ms=2000, start_ms=5000) == []


def test_temporal_segment_builder_overlapping_and_tail_inclusive() -> None:
    """Overlapping temporal windows cover all frames including boundary and partial tail."""
    timestamps = [0, 2000, 4000, 6000, 8000, 10000, 12000]
    segments = build_temporal_segments(
        13_000,
        timestamps,
        window_ms=10_000,
        stride_ms=5_000,
    )
    assert len(segments) == 2
    assert segments[0].start_timestamp_ms == 0
    assert segments[0].end_timestamp_ms == 10_000
    assert segments[0].frame_timestamps_ms == (0, 2000, 4000, 6000, 8000)

    assert segments[1].start_timestamp_ms == 5_000
    assert segments[1].end_timestamp_ms == 13_000
    assert segments[1].frame_timestamps_ms == (6000, 8000, 10000, 12000)


def test_sampling_config_fingerprint_stability() -> None:
    """Sampling config fingerprint is invariant across default equivalents and tracks edits."""
    c1 = VideoSamplingConfig(strategy="uniform", interval_ms=2000, max_frames=60)
    c2 = VideoSamplingConfig(strategy="uniform", interval_ms=2000, max_frames=60)
    c3 = VideoSamplingConfig(strategy="scene_change", scene_threshold=0.30, max_frames=60)
    validate_sampling_config(c1)
    assert compute_sampling_config_fingerprint(c1) == compute_sampling_config_fingerprint(c2)
    assert compute_sampling_config_fingerprint(c1) != compute_sampling_config_fingerprint(c3)


def test_pool_frame_embeddings_mean_and_cancellation_guard() -> None:
    """Mean pooling produces normalized Float32 vectors and rejects zero-norm cancellation."""
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    pooled = pool_frame_embeddings_mean([v1, v2], expected_dim=4)
    assert pooled.dtype == np.float32
    assert abs(l2_norm(pooled) - 1.0) < 1e-5
    np.testing.assert_allclose(
        pooled,
        np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0], dtype=np.float32),
        atol=1e-5,
    )

    with pytest.raises(ValueError, match="near-zero norm"):
        pool_frame_embeddings_mean([v1, -v1], expected_dim=4)


def test_video_score_aggregation_strategies() -> None:
    """Video aggregation cleanly computes max, mean, and top-k mean scores."""
    scores = [0.2, 0.9, 0.5, 0.7]
    assert aggregate_video_scores(scores, strategy="max_frame") == pytest.approx(0.9)
    assert aggregate_video_scores(scores, strategy="mean_frame") == pytest.approx(0.575)
    assert aggregate_video_scores(scores, strategy="top_k_mean", top_k=2) == pytest.approx(0.8)


def test_temporal_iou_smoothing_and_interval_grouping() -> None:
    """tIoU math, moving-average smoothing, gap grouping, and NMS behave deterministically."""
    assert compute_temporal_iou(0, 10_000, 5_000, 15_000) == pytest.approx(1.0 / 3.0)
    assert compute_temporal_iou(0, 5_000, 5_000, 10_000) == pytest.approx(0.0)
    assert compute_temporal_iou(2_000, 2_000, 2_000, 2_000) == pytest.approx(1.0)

    smoothed = smooth_frame_scores([0.2, 0.8, 0.2], window_size=3)
    assert smoothed == pytest.approx([0.5, 0.4, 0.5])

    obs = [
        FrameScoreObservation("f1", "v1", 0, 0.70, frame_number=0),
        FrameScoreObservation("f2", "v1", 2000, 0.90, frame_number=1),
        FrameScoreObservation("f3", "v1", 10000, 0.80, frame_number=2),
        FrameScoreObservation("f4", "v1", 12000, 0.60, frame_number=3),
    ]
    intervals = group_matching_frames_into_intervals(obs, max_gap_ms=3000, min_frames=2)
    assert len(intervals) == 2
    assert intervals[0].start_timestamp_ms == 0
    assert intervals[0].end_timestamp_ms == 2000
    assert intervals[0].peak_timestamp_ms == 2000
    assert intervals[1].start_timestamp_ms == 10000
    assert intervals[1].end_timestamp_ms == 12000

    # Overlapping intervals with NMS threshold
    obs_nms = [
        FrameScoreObservation("a1", "v2", 0, 0.95, frame_number=0),
        FrameScoreObservation("a2", "v2", 5000, 0.95, frame_number=1),
        FrameScoreObservation("a3", "v2", 9000, 0.95, frame_number=2),
    ]
    grouped_nms = group_matching_frames_into_intervals(
        obs_nms, max_gap_ms=6000, min_frames=1, temporal_nms_iou=0.5
    )
    assert len(grouped_nms) == 1
    assert grouped_nms[0].start_timestamp_ms == 0
    assert grouped_nms[0].end_timestamp_ms == 9000


def test_temporal_localization_evaluation_metrics() -> None:
    """Localization metric evaluator accurately scores tIoU thresholds and boundary MAE."""
    gt = [
        TemporalGroundTruthSpan(
            media_asset_id="vid1", start_timestamp_ms=2000, end_timestamp_ms=8000
        )
    ]
    preds = [("vid2", 0, 4000), ("vid1", 3000, 7000)]
    outcome = evaluate_temporal_localization(preds, gt, query_id="q1", k=2)
    assert outcome.max_tiou == pytest.approx(4000 / 6000)
    assert outcome.hit_tiou_0_3 == 1.0
    assert outcome.hit_tiou_0_5 == 1.0
    assert outcome.hit_tiou_0_7 == 0.0
    assert outcome.boundary_mae_ms == pytest.approx(compute_boundary_mae_ms(3000, 7000, 2000, 8000))


def test_local_path_security_blocks_network_and_pipe_protocols() -> None:
    """validate_local_video_path blocks URLs, pipe schemes, and FFmpeg flag smuggling."""
    for bad in [
        "https://example.com/video.mp4",
        "http://127.0.0.1:8000/v.mp4",
        "rtsp://cam/stream",
        "pipe:0",
        "concat:a.mp4|b.mp4",
        "file:///C:/test.mp4",
        "-i",
    ]:
        with pytest.raises(VideoValidationError):
            validate_local_video_path(bad)


def test_parse_rational_rate() -> None:
    """Fractional frame rate parsing avoids eval and handles N/A or zero denominator."""
    assert parse_rational_rate("30000/1001")[1] == pytest.approx(29.97002997)
    assert parse_rational_rate("0/0") == ("0/0", None)
    assert parse_rational_rate("N/A") == ("0/0", None)
