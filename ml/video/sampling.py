"""Deterministic frame sampling and temporal window planning utilities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

SamplingStrategyType = Literal["uniform", "scene_change"]


@dataclass(frozen=True)
class VideoSamplingConfig:
    """Explicit video frame sampling and temporal window configuration."""

    strategy: SamplingStrategyType = "uniform"
    interval_ms: int = 2000
    max_frames: int = 60
    start_ms: int = 0
    end_ms: int | None = None
    scene_threshold: float = 0.30
    max_extract_width: int = 1280
    max_extract_height: int = 720
    segment_window_ms: int = 10000
    segment_stride_ms: int = 5000


@dataclass(frozen=True)
class PlannedSegment:
    """Deterministic temporal window grouping ordered sampled frame indices."""

    segment_index: int
    start_timestamp_ms: int
    end_timestamp_ms: int
    frame_indices: tuple[int, ...]
    frame_timestamps_ms: tuple[int, ...]


def validate_sampling_config(
    config: VideoSamplingConfig,
    *,
    hard_max_frames: int = 300,
) -> None:
    """Validate frame sampling and segmentation bounds before running FFmpeg."""
    if config.strategy not in {"uniform", "scene_change"}:
        raise ValueError("strategy must be 'uniform' or 'scene_change'.")
    if config.interval_ms < 100 or config.interval_ms > 300_000:
        raise ValueError("interval_ms must be between 100 and 300000 milliseconds.")
    if config.max_frames < 1 or config.max_frames > hard_max_frames:
        raise ValueError(f"max_frames must be between 1 and {hard_max_frames}.")
    if config.start_ms < 0:
        raise ValueError("start_ms must be non-negative.")
    if config.end_ms is not None and config.end_ms <= config.start_ms:
        raise ValueError("end_ms must be strictly greater than start_ms.")
    if not (0.01 <= config.scene_threshold <= 0.99):
        raise ValueError("scene_threshold must be between 0.01 and 0.99.")
    if config.max_extract_width < 32 or config.max_extract_height < 32:
        raise ValueError("max_extract_width and max_extract_height must be at least 32.")
    if config.segment_window_ms < 500:
        raise ValueError("segment_window_ms must be at least 500 milliseconds.")
    if config.segment_stride_ms < 250 or config.segment_stride_ms > config.segment_window_ms:
        raise ValueError("segment_stride_ms must be between 250 and segment_window_ms.")


def compute_sampling_config_fingerprint(config: VideoSamplingConfig) -> str:
    """Compute canonical SHA-256 fingerprint for idempotent video run reuse."""
    payload = {
        "strategy": config.strategy,
        "interval_ms": int(config.interval_ms),
        "max_frames": int(config.max_frames),
        "start_ms": int(config.start_ms),
        "end_ms": int(config.end_ms) if config.end_ms is not None else None,
        "scene_threshold": round(float(config.scene_threshold), 6),
        "max_extract_width": int(config.max_extract_width),
        "max_extract_height": int(config.max_extract_height),
        "segment_window_ms": int(config.segment_window_ms),
        "segment_stride_ms": int(config.segment_stride_ms),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def plan_uniform_timestamps_ms(
    duration_ms: int,
    *,
    interval_ms: int = 2000,
    max_frames: int = 60,
    start_ms: int = 0,
    end_ms: int | None = None,
) -> list[int]:
    """Compute deterministic target frame timestamps within video bounds.

    Timestamps stay strictly inside ``[effective_start, effective_end)`` when possible,
    returning a single frame at ``effective_start`` for clips shorter than ``interval_ms``.
    """
    if duration_ms <= 0:
        raise ValueError("duration_ms must be positive.")
    if interval_ms <= 0:
        raise ValueError("interval_ms must be positive.")
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1.")
    if start_ms < 0:
        raise ValueError("start_ms must be non-negative.")

    effective_end = duration_ms if end_ms is None else min(end_ms, duration_ms)
    if start_ms >= effective_end:
        return []

    planned: list[int] = []
    cursor = int(start_ms)
    while cursor < effective_end and len(planned) < max_frames:
        planned.append(cursor)
        cursor += int(interval_ms)

    if not planned:
        planned.append(int(start_ms))
    return planned


def build_temporal_segments(
    duration_ms: int,
    frame_timestamps_ms: Sequence[int],
    *,
    window_ms: int = 10000,
    stride_ms: int = 5000,
) -> list[PlannedSegment]:
    """Group sampled frames into overlapping deterministic temporal windows.

    Interior windows include frames in ``[w_start, w_end)``; a window covering the end
    of the video uses ``[w_start, w_end]`` inclusive so boundary frames are never lost.
    Empty windows with zero sampled frames are omitted rather than fabricated.
    """
    if duration_ms <= 0:
        raise ValueError("duration_ms must be positive.")
    if window_ms <= 0 or stride_ms <= 0:
        raise ValueError("window_ms and stride_ms must be positive.")
    if stride_ms > window_ms:
        raise ValueError("stride_ms must not exceed window_ms.")
    if not frame_timestamps_ms:
        return []

    sorted_pairs = sorted(enumerate(frame_timestamps_ms), key=lambda pair: (pair[1], pair[0]))
    effective_end = max(duration_ms, sorted_pairs[-1][1])

    segments: list[PlannedSegment] = []
    seen_spans: set[tuple[int, int, tuple[int, ...]]] = set()
    w_start = 0

    while w_start < effective_end or (w_start == 0 and effective_end > 0):
        w_end = min(w_start + window_ms, effective_end)
        is_tail = w_end >= effective_end

        matched = [
            (idx, ts)
            for idx, ts in sorted_pairs
            if (ts >= w_start and (ts <= w_end if is_tail else ts < w_end))
        ]
        if matched:
            idx_tuple = tuple(idx for idx, _ in matched)
            ts_tuple = tuple(int(ts) for _, ts in matched)
            dedup_key = (int(w_start), int(w_end), idx_tuple)
            if dedup_key not in seen_spans:
                seen_spans.add(dedup_key)
                segments.append(
                    PlannedSegment(
                        segment_index=len(segments),
                        start_timestamp_ms=int(w_start),
                        end_timestamp_ms=max(int(w_end), ts_tuple[-1]),
                        frame_indices=idx_tuple,
                        frame_timestamps_ms=ts_tuple,
                    )
                )

        if is_tail:
            break
        w_start += stride_ms

    return segments
