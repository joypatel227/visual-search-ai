"""Explainable heuristic feature-based second-stage re-ranker."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ml.retrieval.reranking.features import RerankFeatureVector


@dataclass(frozen=True)
class FeatureContribution:
    """Auditable per-feature breakdown for one candidate."""

    available: bool
    raw_value: float | None
    weight: float
    weighted_contribution: float


@dataclass(frozen=True)
class RerankedItem:
    """Second-stage re-ranked candidate preserving initial/final score & rank delta."""

    media_asset_id: str
    initial_rank: int
    initial_score: float
    final_rank: int
    final_score: float
    rank_delta: int
    ranking_strategy: str
    feature_contributions: dict[str, FeatureContribution]
    applied_constraints: tuple[str, ...] = ()
    limitations: tuple[str, ...] = field(default_factory=tuple)

    def to_explanation_dict(self) -> dict[str, Any]:
        return {
            "initial_rank": self.initial_rank,
            "initial_score": round(self.initial_score, 6),
            "final_rank": self.final_rank,
            "final_score": round(self.final_score, 6),
            "rank_delta": self.rank_delta,
            "ranking_strategy": self.ranking_strategy,
            "applied_constraints": list(self.applied_constraints),
            "feature_contributions": {
                k: {
                    "available": v.available,
                    "raw_value": round(v.raw_value, 6) if v.raw_value is not None else None,
                    "weight": round(v.weight, 6),
                    "weighted_contribution": round(v.weighted_contribution, 6),
                }
                for k, v in self.feature_contributions.items()
            },
            "limitations": list(self.limitations),
        }


class FeatureBasedReranker:
    """Heuristic linear second-stage re-ranker over bounded hard-constraint-safe pools.

    Explicitly avoids pretending unavailable features equal neutral defaults and labels all
    scores as non-probabilistic heuristic ranking signals rather than a neural cross-encoder.
    """

    STRATEGY_NAME = "heuristic_feature_based_reranker"

    def __init__(
        self,
        *,
        fused_base_weight: float = 0.50,
        feature_weights: Mapping[str, float] | None = None,
    ) -> None:
        if not math.isfinite(fused_base_weight) or fused_base_weight < 0.0:
            raise ValueError("fused_base_weight must be finite and >= 0.0.")
        self.fused_base_weight = float(fused_base_weight)
        self.feature_weights: dict[str, float] = {}
        for k, v in (feature_weights or {}).items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Re-ranker weight for '{k}' must be finite.")
            self.feature_weights[k] = fv

    def rerank(
        self,
        candidates: Sequence[RerankFeatureVector],
        *,
        applied_constraints: Sequence[str] = (),
        rerank_limit: int | None = None,
    ) -> list[RerankedItem]:
        """Re-rank bounded candidate pool deterministically and attach explanations."""
        if not candidates:
            return []

        pool = list(candidates[:rerank_limit] if rerank_limit is not None else candidates)
        tail = list(candidates[rerank_limit:] if rerank_limit is not None else ())
        all_known_features = sorted(self.feature_weights.keys())
        limitations = (
            "Heuristic linear feature combination re-ranks bounded first-stage candidates only; "
            "it is not a trained neural cross-encoder and cannot recover unretrieved items.",
        )

        scored: list[tuple[RerankFeatureVector, float, dict[str, FeatureContribution]]] = []
        for fv in pool:
            base_contrib = self.fused_base_weight * fv.normalized_initial_score
            contribs: dict[str, FeatureContribution] = {
                "fused_base": FeatureContribution(
                    available=True,
                    raw_value=fv.normalized_initial_score,
                    weight=self.fused_base_weight,
                    weighted_contribution=base_contrib,
                )
            }
            total_score = base_contrib
            for fname in all_known_features:
                w = self.feature_weights[fname]
                is_avail = fname in fv.available_features
                if is_avail:
                    raw_val = fv.feature_values[fname]
                    wc = w * raw_val
                    total_score += wc
                    contribs[fname] = FeatureContribution(
                        available=True,
                        raw_value=raw_val,
                        weight=w,
                        weighted_contribution=wc,
                    )
                else:
                    contribs[fname] = FeatureContribution(
                        available=False,
                        raw_value=None,
                        weight=w,
                        weighted_contribution=0.0,
                    )
            scored.append((fv, total_score, contribs))

        scored.sort(key=lambda row: (-row[1], row[0].initial_rank, row[0].media_asset_id))
        min_head_score = scored[-1][1] if scored else 0.0

        results: list[RerankedItem] = []
        for final_rank, (fv, final_score, contribs) in enumerate(scored, start=1):
            results.append(
                RerankedItem(
                    media_asset_id=fv.media_asset_id,
                    initial_rank=fv.initial_rank,
                    initial_score=fv.initial_score,
                    final_rank=final_rank,
                    final_score=float(final_score),
                    rank_delta=fv.initial_rank - final_rank,
                    ranking_strategy=self.STRATEGY_NAME,
                    feature_contributions=contribs,
                    applied_constraints=tuple(applied_constraints),
                    limitations=limitations,
                )
            )

        # Preserve items beyond rerank_limit in original fused order strictly after head.
        for offset_idx, fv in enumerate(tail, start=len(results) + 1):
            fallback_score = min_head_score - 1e-4 * (offset_idx - len(results))
            contribs = {
                "fused_base": FeatureContribution(
                    available=True,
                    raw_value=fv.normalized_initial_score,
                    weight=self.fused_base_weight,
                    weighted_contribution=fv.normalized_initial_score * self.fused_base_weight,
                )
            }
            results.append(
                RerankedItem(
                    media_asset_id=fv.media_asset_id,
                    initial_rank=fv.initial_rank,
                    initial_score=fv.initial_score,
                    final_rank=offset_idx,
                    final_score=float(fallback_score),
                    rank_delta=fv.initial_rank - offset_idx,
                    ranking_strategy="fused_tail_unreranked",
                    feature_contributions=contribs,
                    applied_constraints=tuple(applied_constraints),
                    limitations=limitations,
                )
            )

        return results
