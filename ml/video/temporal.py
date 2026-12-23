"""Temporal segment pooling, frame-score aggregation, smoothing, tIoU, and grouping."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ml.embeddings.math import l2_norm, l2_normalize, validate_embedding_array

ScoreAggregationStrategy = Literal["max_frame", "top_k_mean", "mean_frame"]


@dataclass(frozen=True)
class FrameScoreObservation:
    """Single scored video frame observation for temporal localization or aggregation."""

    frame_id: str
    media_asset_id: str
    timestamp_ms: int
    similarity_score: float
    vector_id: int | None = None
    frame_number: int = 0


@dataclass(frozen=True)
class TemporalIntervalMatch:
    """Contiguous localized time interval formed by grouping nearby matching frames."""

    media_asset_id: str
    start_timestamp_ms: int
    end_timestamp_ms: int
    peak_timestamp_ms: int
    frame_count: int
    max_similarity: float
    mean_similarity: float
    smoothed_peak_similarity: float
    matching_frame_ids: tuple[str, ...]
    matching_timestamps_ms: tuple[int, ...]


def pool_frame_embeddings_mean(
    vectors: Sequence[np.ndarray],
    *,
    expected_dim: int | None = None,
    near_zero_eps: float = 1e-6,
) -> np.ndarray:
    """Compute normalized Float32 mean-pooled segment embedding from frame vectors.

    Mean pooling provides a training-free semantic summary over a temporal window; it does
    not model motion dynamics or frame order.
    """
    if not vectors:
        raise ValueError("Cannot pool an empty sequence of frame embeddings.")

    validated = [
        validate_embedding_array(
            vec,
            expected_dim=expected_dim,
            allow_batch=False,
            require_finite=True,
        )
        for vec in vectors
    ]
    first_dim = int(validated[0].shape[0])
    for arr in validated[1:]:
        if int(arr.shape[0]) != first_dim:
            raise ValueError(
                f"Frame embedding dimension mismatch during pooling: {arr.shape[0]} vs {first_dim}."
            )

    stacked = np.stack(validated, axis=0).astype(np.float32, copy=False)
    mean_vec = np.mean(stacked, axis=0, dtype=np.float32)
    norm_val = l2_norm(mean_vec)
    if not math.isfinite(norm_val) or norm_val < near_zero_eps:
        raise ValueError("Mean-pooled segment vector has near-zero norm and cannot be normalized.")
    return l2_normalize(mean_vec)


def aggregate_video_scores(
    scores: Sequence[float],
    *,
    strategy: ScoreAggregationStrategy = "max_frame",
    top_k: int = 3,
) -> float:
    """Aggregate frame-level cosine similarities into a single video relevance score."""
    if not scores:
        raise ValueError("Cannot aggregate an empty list of scores.")
    cleaned = [float(s) for s in scores]
    if not all(math.isfinite(s) for s in cleaned):
        raise ValueError("Frame scores must be finite.")

    if strategy == "max_frame":
        return float(max(cleaned))
    if strategy == "mean_frame":
        return float(sum(cleaned) / len(cleaned))
    if strategy == "top_k_mean":
        k = max(1, min(int(top_k), len(cleaned)))
        top_scores = sorted(cleaned, reverse=True)[:k]
        return float(sum(top_scores) / len(top_scores))
    raise ValueError(f"Unsupported video score aggregation strategy: {strategy}")


def smooth_frame_scores(
    scores: Sequence[float],
    *,
    window_size: int = 1,
) -> list[float]:
    """Apply centered moving-average temporal smoothing over chronologically sorted scores."""
    if not scores:
        return []
    if window_size < 1:
        raise ValueError("smoothing window_size must be at least 1.")
    if window_size == 1 or len(scores) == 1:
        return [float(s) for s in scores]

    half = window_size // 2
    n = len(scores)
    smoothed: list[float] = []
    for idx in range(n):
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        slice_vals = scores[lo:hi]
        smoothed.append(float(sum(slice_vals) / len(slice_vals)))
    return smoothed


def compute_temporal_iou(
    start_a_ms: int,
    end_a_ms: int,
    start_b_ms: int,
    end_b_ms: int,
) -> float:
    """Compute exact 1D temporal Intersection over Union strictly within [0.0, 1.0]."""
    if end_a_ms < start_a_ms or end_b_ms < start_b_ms:
        raise ValueError("Interval end timestamp must not precede start timestamp.")

    len_a = end_a_ms - start_a_ms
    len_b = end_b_ms - start_b_ms
    if len_a == 0 and len_b == 0:
        return 1.0 if start_a_ms == start_b_ms else 0.0

    inter_start = max(start_a_ms, start_b_ms)
    inter_end = min(end_a_ms, end_b_ms)
    intersection = max(0, inter_end - inter_start)
    union = len_a + len_b - intersection
    if union <= 0:
        return 0.0
    return float(max(0.0, min(1.0, intersection / union)))


def group_matching_frames_into_intervals(
    observations: Sequence[FrameScoreObservation],
    *,
    max_gap_ms: int = 3000,
    min_frames: int = 1,
    smoothing_window: int = 1,
    temporal_nms_iou: float | None = None,
    interval_padding_ms: int = 0,
) -> list[TemporalIntervalMatch]:
    """Group matching frames within each video into ranked contiguous temporal intervals."""
    if max_gap_ms < 0:
        raise ValueError("max_gap_ms must be non-negative.")
    if min_frames < 1:
        raise ValueError("min_frames must be at least 1.")
    if interval_padding_ms < 0:
        raise ValueError("interval_padding_ms must be non-negative.")

    by_video: dict[str, list[FrameScoreObservation]] = {}
    for obs in observations:
        by_video.setdefault(obs.media_asset_id, []).append(obs)

    intervals: list[TemporalIntervalMatch] = []
    for media_id, items in by_video.items():
        ordered = sorted(items, key=lambda o: (o.timestamp_ms, o.frame_number, o.frame_id))
        smoothed_vals = smooth_frame_scores(
            [o.similarity_score for o in ordered],
            window_size=smoothing_window,
        )

        clusters: list[list[tuple[FrameScoreObservation, float]]] = []
        current_cluster: list[tuple[FrameScoreObservation, float]] = []

        for obs, sm_score in zip(ordered, smoothed_vals, strict=True):
            if not current_cluster:
                current_cluster.append((obs, sm_score))
                continue
            prev_obs = current_cluster[-1][0]
            if obs.timestamp_ms - prev_obs.timestamp_ms <= max_gap_ms:
                current_cluster.append((obs, sm_score))
            else:
                clusters.append(current_cluster)
                current_cluster = [(obs, sm_score)]
        if current_cluster:
            clusters.append(current_cluster)

        video_intervals: list[TemporalIntervalMatch] = []
        for cluster in clusters:
            if len(cluster) < min_frames:
                continue
            raw_scores = [pair[0].similarity_score for pair in cluster]
            sm_scores = [pair[1] for pair in cluster]
            best_idx = max(range(len(cluster)), key=lambda idx: raw_scores[idx])
            start_ts = max(0, cluster[0][0].timestamp_ms - interval_padding_ms)
            end_ts = cluster[-1][0].timestamp_ms + interval_padding_ms
            video_intervals.append(
                TemporalIntervalMatch(
                    media_asset_id=media_id,
                    start_timestamp_ms=int(start_ts),
                    end_timestamp_ms=int(end_ts),
                    peak_timestamp_ms=int(cluster[best_idx][0].timestamp_ms),
                    frame_count=len(cluster),
                    max_similarity=float(max(raw_scores)),
                    mean_similarity=float(sum(raw_scores) / len(raw_scores)),
                    smoothed_peak_similarity=float(max(sm_scores)),
                    matching_frame_ids=tuple(pair[0].frame_id for pair in cluster),
                    matching_timestamps_ms=tuple(int(pair[0].timestamp_ms) for pair in cluster),
                )
            )

        if (
            temporal_nms_iou is not None
            and 0.0 < temporal_nms_iou < 1.0
            and len(video_intervals) > 1
        ):
            sorted_vid = sorted(
                video_intervals,
                key=lambda iv: (-iv.max_similarity, -iv.frame_count, iv.start_timestamp_ms),
            )
            kept: list[TemporalIntervalMatch] = []
            for candidate in sorted_vid:
                if any(
                    compute_temporal_iou(
                        candidate.start_timestamp_ms,
                        candidate.end_timestamp_ms,
                        selected.start_timestamp_ms,
                        selected.end_timestamp_ms,
                    )
                    >= temporal_nms_iou
                    for selected in kept
                ):
                    continue
                kept.append(candidate)
            intervals.extend(kept)
        else:
            intervals.extend(video_intervals)

    return sorted(
        intervals,
        key=lambda iv: (
            -iv.max_similarity,
            -iv.smoothed_peak_similarity,
            -iv.frame_count,
            iv.media_asset_id,
            iv.start_timestamp_ms,
        ),
    )
