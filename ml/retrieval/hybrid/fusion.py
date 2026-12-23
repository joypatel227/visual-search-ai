"""Reciprocal Rank Fusion (RRF), Weighted RRF, and Score Normalization."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

NormalizationMethod = Literal["minmax", "rank", "zscore"]


@dataclass(frozen=True)
class ChannelCandidate:
    """Single domain-native retrieval candidate with strict provenance before aggregation."""

    candidate_id: str
    parent_media_id: str
    channel: str
    domain: str
    rank: int
    raw_score: float
    model_id: str | None = None
    region_id: str | None = None
    frame_id: str | None = None
    segment_id: str | None = None
    timestamp_ms: int | None = None
    start_timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FusedCandidate:
    """Parent-level aggregated and fused retrieval candidate preserving full provenance."""

    parent_media_id: str
    fused_score: float
    initial_rank: int
    fusion_strategy: str
    channel_ranks: dict[str, int] = field(default_factory=dict)
    channel_raw_scores: dict[str, float] = field(default_factory=dict)
    channel_normalized_scores: dict[str, float] = field(default_factory=dict)
    matched_channels: tuple[str, ...] = ()
    best_region: ChannelCandidate | None = None
    best_frame: ChannelCandidate | None = None
    best_segment: ChannelCandidate | None = None
    best_lexical: ChannelCandidate | None = None
    matched_timestamps_ms: list[int] = field(default_factory=list)
    matched_region_ids: list[str] = field(default_factory=list)
    primary_domain: str = "image"


def convert_fts5_bm25_to_positive_relevance(raw_bm25: float) -> float:
    """Convert SQLite FTS5 BM25 score (smaller/more-negative is better) to higher-is-better.

    SQLite ``bm25()`` returns negative values where more-negative values indicate stronger
    matches. Negating ``raw_bm25`` preserves strict ordinal spacing for rank/score fusion
    without presenting the signal as a probability.
    """
    val = float(raw_bm25)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite BM25 score encountered: {raw_bm25}")
    return float(-val)


def normalize_channel_scores(
    scores_by_id: Mapping[str, float],
    *,
    method: NormalizationMethod = "minmax",
) -> dict[str, float]:
    """Normalize per-channel higher-is-better scores cleanly across arbitrary distributions.

    Constant distributions normalize deterministically to ``1.0`` per candidate (instead of
    zero/NaN) so constant-score candidate channels still retain presence cleanly.
    ``zscore`` applies a logistic squash ``1 / (1 + exp(-z))`` strictly for bounded [0, 1]
    monotonic combination while never representing calibrated probabilities.
    """
    if not scores_by_id:
        return {}

    cleaned: dict[str, float] = {}
    for key, raw in scores_by_id.items():
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Candidate '{key}' has non-finite score: {raw}")
        cleaned[key] = val

    if method == "rank":
        ordered = sorted(cleaned.items(), key=lambda kv: (-kv[1], kv[0]))
        n = len(ordered)
        if n == 1:
            return {ordered[0][0]: 1.0}
        return {
            doc_id: float(1.0 - (idx / float(n - 1))) for idx, (doc_id, _) in enumerate(ordered)
        }

    values = list(cleaned.values())
    if method == "minmax":
        lo = min(values)
        hi = max(values)
        span = hi - lo
        if span <= 1e-12:
            return {doc_id: 1.0 for doc_id in cleaned}
        return {doc_id: float((val - lo) / span) for doc_id, val in cleaned.items()}

    if method == "zscore":
        mean_v = sum(values) / float(len(values))
        var_v = sum((v - mean_v) ** 2 for v in values) / float(len(values))
        std_v = math.sqrt(var_v)
        if std_v <= 1e-12:
            return {doc_id: 0.5 for doc_id in cleaned}
        out: dict[str, float] = {}
        for doc_id, val in cleaned.items():
            z = max(-20.0, min(20.0, (val - mean_v) / std_v))
            out[doc_id] = float(1.0 / (1.0 + math.exp(-z)))
        return out

    raise ValueError(f"Unsupported normalization method: '{method}'.")


def _aggregate_channel_to_parent(
    candidates: Sequence[ChannelCandidate],
) -> tuple[
    list[tuple[str, int, float, ChannelCandidate]],
    dict[str, list[int]],
    dict[str, list[str]],
]:
    """Aggregate multiple sub-items (regions, frames, segments) per parent cleanly without
    rewarding videos solely for having more frames or images for having more regions.

    Uses the best (highest score / lowest 1-based rank) representative candidate per parent.
    """
    best_by_parent: dict[str, ChannelCandidate] = {}
    ts_by_parent: dict[str, list[int]] = {}
    reg_by_parent: dict[str, list[str]] = {}

    for cand in candidates:
        if cand.rank < 1:
            raise ValueError(f"Candidate rank must be 1-based integer >= 1 (got {cand.rank}).")
        if not math.isfinite(cand.raw_score):
            raise ValueError(f"Candidate raw_score must be finite (got {cand.raw_score}).")

        if cand.timestamp_ms is not None:
            ts_list = ts_by_parent.setdefault(cand.parent_media_id, [])
            if cand.timestamp_ms not in ts_list:
                ts_list.append(int(cand.timestamp_ms))
        if cand.region_id is not None:
            reg_list = reg_by_parent.setdefault(cand.parent_media_id, [])
            if cand.region_id not in reg_list:
                reg_list.append(cand.region_id)

        prev = best_by_parent.get(cand.parent_media_id)
        if (
            prev is None
            or (cand.rank < prev.rank)
            or (cand.rank == prev.rank and cand.raw_score > prev.raw_score)
        ):
            best_by_parent[cand.parent_media_id] = cand

    ordered = sorted(
        best_by_parent.values(),
        key=lambda c: (c.rank, -c.raw_score, c.parent_media_id),
    )
    ranked_rows = [
        (c.parent_media_id, idx, float(c.raw_score), c) for idx, c in enumerate(ordered, start=1)
    ]
    return ranked_rows, ts_by_parent, reg_by_parent


def _attach_channel_provenance(
    fused_map: dict[str, FusedCandidate],
    *,
    parent_id: str,
    channel: str,
    cand: ChannelCandidate,
    timestamps_map: Mapping[str, list[int]],
    regions_map: Mapping[str, list[str]],
) -> None:
    target = fused_map[parent_id]
    if cand.domain == "region" and (
        target.best_region is None or cand.raw_score > target.best_region.raw_score
    ):
        target.best_region = cand
    elif cand.domain == "video_frame" and (
        target.best_frame is None or cand.raw_score > target.best_frame.raw_score
    ):
        target.best_frame = cand
    elif cand.domain == "video_segment" and (
        target.best_segment is None or cand.raw_score > target.best_segment.raw_score
    ):
        target.best_segment = cand
    elif cand.domain == "lexical" and (
        target.best_lexical is None or cand.raw_score > target.best_lexical.raw_score
    ):
        target.best_lexical = cand

    for ts in timestamps_map.get(parent_id, ()):
        if ts not in target.matched_timestamps_ms:
            target.matched_timestamps_ms.append(ts)
    target.matched_timestamps_ms.sort()

    for rid in regions_map.get(parent_id, ()):
        if rid not in target.matched_region_ids:
            target.matched_region_ids.append(rid)


def compute_rrf(
    channel_candidates: Mapping[str, Sequence[ChannelCandidate]],
    *,
    k: int = 60,
    channel_weights: Mapping[str, float] | None = None,
) -> list[FusedCandidate]:
    """Compute Reciprocal Rank Fusion or Weighted RRF across heterogeneous channels.

    ``WeightedRRF(d) = sum(w_i / (k + rank_i(d)))`` with strict 1-based ranks.
    """
    if k < 1:
        raise ValueError(f"RRF smoothing constant k must be >= 1 (got {k}).")

    weights: dict[str, float] = {}
    for ch in channel_candidates:
        w = 1.0 if channel_weights is None else float(channel_weights.get(ch, 1.0))
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Invalid RRF weight for channel '{ch}': {w}")
        weights[ch] = w

    strategy_name = (
        "weighted_rrf"
        if channel_weights is not None and any(abs(w - 1.0) > 1e-9 for w in weights.values())
        else "rrf"
    )
    fused_map: dict[str, FusedCandidate] = {}
    channels_by_parent: dict[str, list[str]] = {}

    for channel, cands in channel_candidates.items():
        w = weights[channel]
        if w <= 0.0 or not cands:
            continue
        ranked_rows, ts_map, reg_map = _aggregate_channel_to_parent(cands)
        rank_norms = normalize_channel_scores(
            {pid: raw for pid, _r, raw, _c in ranked_rows},
            method="rank",
        )
        for pid, eff_rank, raw_score, rep_cand in ranked_rows:
            contrib = w / float(k + eff_rank)
            if pid not in fused_map:
                fused_map[pid] = FusedCandidate(
                    parent_media_id=pid,
                    fused_score=0.0,
                    initial_rank=0,
                    fusion_strategy=strategy_name,
                    primary_domain=rep_cand.domain,
                )
            entry = fused_map[pid]
            entry.fused_score += contrib
            entry.channel_ranks[channel] = eff_rank
            entry.channel_raw_scores[channel] = raw_score
            entry.channel_normalized_scores[channel] = rank_norms[pid]
            channels_by_parent.setdefault(pid, []).append(channel)
            _attach_channel_provenance(
                fused_map,
                parent_id=pid,
                channel=channel,
                cand=rep_cand,
                timestamps_map=ts_map,
                regions_map=reg_map,
            )

    for pid, entry in fused_map.items():
        entry.matched_channels = tuple(sorted(set(channels_by_parent.get(pid, ()))))

    ordered = sorted(
        fused_map.values(),
        key=lambda fc: (
            -fc.fused_score,
            min(fc.channel_ranks.values()) if fc.channel_ranks else 999999,
            fc.parent_media_id,
        ),
    )
    for idx, item in enumerate(ordered, start=1):
        item.initial_rank = idx
    return ordered


def compute_weighted_score_fusion(
    channel_candidates: Mapping[str, Sequence[ChannelCandidate]],
    *,
    normalization: NormalizationMethod = "minmax",
    channel_weights: Mapping[str, float] | None = None,
) -> list[FusedCandidate]:
    """Compute normalized weighted score fusion ``sum(weight_i * normalized_score_i)``."""
    weights: dict[str, float] = {}
    for ch in channel_candidates:
        w = 1.0 if channel_weights is None else float(channel_weights.get(ch, 1.0))
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Invalid score fusion weight for channel '{ch}': {w}")
        weights[ch] = w

    fused_map: dict[str, FusedCandidate] = {}
    channels_by_parent: dict[str, list[str]] = {}

    for channel, cands in channel_candidates.items():
        w = weights[channel]
        if w <= 0.0 or not cands:
            continue
        ranked_rows, ts_map, reg_map = _aggregate_channel_to_parent(cands)
        raw_by_parent = {pid: raw for pid, _r, raw, _c in ranked_rows}
        norm_by_parent = normalize_channel_scores(raw_by_parent, method=normalization)

        for pid, eff_rank, raw_score, rep_cand in ranked_rows:
            norm_score = norm_by_parent[pid]
            if pid not in fused_map:
                fused_map[pid] = FusedCandidate(
                    parent_media_id=pid,
                    fused_score=0.0,
                    initial_rank=0,
                    fusion_strategy=f"weighted_score_{normalization}",
                    primary_domain=rep_cand.domain,
                )
            entry = fused_map[pid]
            entry.fused_score += w * norm_score
            entry.channel_ranks[channel] = eff_rank
            entry.channel_raw_scores[channel] = raw_score
            entry.channel_normalized_scores[channel] = norm_score
            channels_by_parent.setdefault(pid, []).append(channel)
            _attach_channel_provenance(
                fused_map,
                parent_id=pid,
                channel=channel,
                cand=rep_cand,
                timestamps_map=ts_map,
                regions_map=reg_map,
            )

    for pid, entry in fused_map.items():
        entry.matched_channels = tuple(sorted(set(channels_by_parent.get(pid, ()))))

    ordered = sorted(
        fused_map.values(),
        key=lambda fc: (
            -fc.fused_score,
            min(fc.channel_ranks.values()) if fc.channel_ranks else 999999,
            fc.parent_media_id,
        ),
    )
    for idx, item in enumerate(ordered, start=1):
        item.initial_rank = idx
    return ordered
