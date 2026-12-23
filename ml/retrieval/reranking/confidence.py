"""Heuristic confidence diagnostics and optional no-match threshold evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RetrievalConfidenceSignals:
    """Transparent uncalibrated retrieval diagnostics across dense/sparse evidence."""

    has_candidates: bool
    max_semantic_similarity: float | None
    top1_top2_margin: float | None
    max_channel_agreement: int
    constraints_satisfied: bool
    no_match_triggered: bool
    no_match_reason: str | None = None
    disclaimer: str = (
        "Confidence signals are heuristic uncalibrated indicators (cosine similarity, "
        "score margin, and channel overlap), not calibrated statistical probabilities."
    )
    notes: tuple[str, ...] = field(default_factory=tuple)


def evaluate_retrieval_confidence(
    *,
    final_scores: Sequence[float],
    semantic_scores: Sequence[float | None],
    channel_agreement_counts: Sequence[int],
    constraints_satisfied: bool = True,
    min_dense_confidence: float | None = None,
    has_lexical_exact_match: bool = False,
) -> RetrievalConfidenceSignals:
    """Inspect top-candidate separation and optionally trigger clean no-match behavior."""
    if not final_scores:
        return RetrievalConfidenceSignals(
            has_candidates=False,
            max_semantic_similarity=None,
            top1_top2_margin=None,
            max_channel_agreement=0,
            constraints_satisfied=constraints_satisfied,
            no_match_triggered=True,
            no_match_reason="Zero candidates passed retrieval channels and hard constraints.",
        )

    valid_sem = [float(s) for s in semantic_scores if s is not None]
    max_sem = max(valid_sem) if valid_sem else None
    margin = float(final_scores[0] - final_scores[1]) if len(final_scores) >= 2 else None
    max_agree = max(channel_agreement_counts) if channel_agreement_counts else 0

    no_match = False
    reason: str | None = None
    if (
        min_dense_confidence is not None
        and not has_lexical_exact_match
        and (max_sem is None or max_sem < min_dense_confidence)
    ):
        no_match = True
        reason = (
            f"Maximum dense semantic similarity ({max_sem}) is below configured heuristic "
            f"no-match threshold ({min_dense_confidence}) without exact lexical match."
        )

    notes: list[str] = []
    if not constraints_satisfied:
        notes.append(
            "Strict candidate constraint satisfaction could not be confirmed for all hits."
        )
    if margin is not None and margin < 0.01:
        notes.append("Small top-1 vs top-2 margin indicates ambiguous visual/lexical separation.")

    return RetrievalConfidenceSignals(
        has_candidates=True,
        max_semantic_similarity=round(max_sem, 6) if max_sem is not None else None,
        top1_top2_margin=round(margin, 6) if margin is not None else None,
        max_channel_agreement=int(max_agree),
        constraints_satisfied=constraints_satisfied,
        no_match_triggered=no_match,
        no_match_reason=reason,
        notes=tuple(notes),
    )
