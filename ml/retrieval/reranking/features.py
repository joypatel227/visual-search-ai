"""Bounded feature extraction with explicit availability masks for explainable re-ranking."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RerankFeatureVector:
    """Extracted candidate features with strict availability tracking (no misleading defaults)."""

    media_asset_id: str
    initial_rank: int
    initial_score: float
    normalized_initial_score: float
    feature_values: dict[str, float]
    available_features: frozenset[str]
    notes: tuple[str, ...] = field(default_factory=tuple)


def extract_candidate_features(
    *,
    media_asset_id: str,
    initial_rank: int,
    initial_score: float,
    normalized_initial_score: float,
    global_semantic: float | None = None,
    best_region_semantic: float | None = None,
    lexical_relevance: float | None = None,
    exact_filename_match: float | None = None,
    caption_phrase_match: float | None = None,
    detector_confidence: float | None = None,
    positive_concept_score: float | None = None,
    negative_concept_penalty: float | None = None,
    spatial_satisfaction: float | None = None,
    video_frame_similarity: float | None = None,
    video_segment_similarity: float | None = None,
    temporal_consistency: float | None = None,
) -> RerankFeatureVector:
    """Collect only genuinely observed finite features into a candidate feature vector."""
    raw_candidates: dict[str, float | None] = {
        "global_semantic": global_semantic,
        "best_region_semantic": best_region_semantic,
        "lexical_relevance": lexical_relevance,
        "exact_filename_match": exact_filename_match,
        "caption_phrase_match": caption_phrase_match,
        "detector_confidence": detector_confidence,
        "positive_concept_score": positive_concept_score,
        "negative_concept_penalty": negative_concept_penalty,
        "spatial_satisfaction": spatial_satisfaction,
        "video_frame_similarity": video_frame_similarity,
        "video_segment_similarity": video_segment_similarity,
        "temporal_consistency": temporal_consistency,
    }
    values: dict[str, float] = {}
    available: set[str] = set()
    for name, val in raw_candidates.items():
        if val is None:
            continue
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Re-ranking feature '{name}' must be finite (got {val}).")
        values[name] = fval
        available.add(name)

    return RerankFeatureVector(
        media_asset_id=media_asset_id,
        initial_rank=initial_rank,
        initial_score=float(initial_score),
        normalized_initial_score=float(normalized_initial_score),
        feature_values=values,
        available_features=frozenset(available),
    )


def compute_exact_filename_score(
    original_filename: str,
    *,
    filename_tokens: Sequence[str],
    query_terms: Sequence[str],
) -> float | None:
    """Compute exact lexical match strength against asset filename without partial stem bloat."""
    if not filename_tokens and not query_terms:
        return None
    fn_lower = original_filename.strip().lower()
    stem = fn_lower.rsplit(".", maxsplit=1)[0]

    for tok in filename_tokens:
        clean = tok.strip().lower()
        if clean and clean in fn_lower:
            return 1.0

    if not query_terms:
        return 0.0
    stem_parts = {p for p in stem.replace("-", "_").split("_") if p}
    if not stem_parts:
        return 0.0
    hits = sum(1 for qt in query_terms if qt.lower() in stem_parts)
    if hits == 0:
        return 0.0
    return float(min(1.0, hits / float(len(stem_parts))))


def compute_caption_phrase_score(
    captions: Sequence[str],
    *,
    normalized_query: str | None,
    lexical_phrases: Sequence[str],
) -> float | None:
    """Compute exact phrase match strength over verified captions."""
    if not captions or (not normalized_query and not lexical_phrases):
        return None
    lower_caps = [" ".join(c.lower().split()) for c in captions if c and c.strip()]
    if not lower_caps:
        return None

    for phrase in lexical_phrases:
        p = " ".join(phrase.lower().split())
        if p and any(p in cap for cap in lower_caps):
            return 1.0

    if normalized_query:
        nq = " ".join(normalized_query.lower().split())
        if len(nq) >= 3 and any(nq in cap for cap in lower_caps):
            return 1.0
    return 0.0
