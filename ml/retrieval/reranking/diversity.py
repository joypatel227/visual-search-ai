"""Maximal Marginal Relevance (MMR) optional result diversification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ml.embeddings.math import validate_embedding_array


@dataclass(frozen=True)
class DiversifiedSelection:
    """Selected candidate ID alongside its MMR utility and redundancy penalty."""

    media_asset_id: str
    relevance_score: float
    mmr_score: float
    max_similarity_to_selected: float | None
    has_embedding: bool


def apply_mmr_diversification(
    ranked_candidates: Sequence[tuple[str, float]],
    embeddings_by_id: Mapping[str, np.ndarray],
    *,
    top_k: int,
    lambda_param: float = 0.75,
) -> list[DiversifiedSelection]:
    """Select up to ``top_k`` diverse items using exact Maximal Marginal Relevance.

    ``MMR(d) = lambda * relevance(d) - (1 - lambda) * max_{s in Selected} dot(e_d, e_s)``

    Expects compatible L2-normalized Float32 embeddings. When a candidate lacks a valid
    compatible embedding, its pairwise redundancy term is treated as absent (``None``,
    contributing ``0.0`` penalty) and logged transparently via ``has_embedding=False``.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if not math.isfinite(lambda_param) or not (0.0 <= lambda_param <= 1.0):
        raise ValueError("lambda_param must be between 0.0 and 1.0.")
    if not ranked_candidates:
        return []

    validated_vecs: dict[str, np.ndarray] = {}
    expected_dim: int | None = None
    for mid, vec in embeddings_by_id.items():
        arr = validate_embedding_array(vec, allow_batch=False, require_finite=True)
        if expected_dim is None:
            expected_dim = int(arr.shape[0])
        elif int(arr.shape[0]) != expected_dim:
            raise ValueError(
                f"Incompatible embedding dimensions in MMR pool: {arr.shape[0]} vs {expected_dim}."
            )
        validated_vecs[mid] = arr

    # Normalize relevance values linearly to [0, 1] only for balanced comparison against
    # unit-vector cosine similarity in [-1, 1], keeping raw relevance preserved in output.
    raw_rels = [float(sc) for _, sc in ranked_candidates]
    if not all(math.isfinite(v) for v in raw_rels):
        raise ValueError("Candidate relevance scores for MMR must be finite.")
    lo = min(raw_rels)
    hi = max(raw_rels)
    span = hi - lo

    def _norm_rel(val: float) -> float:
        return 1.0 if span <= 1e-12 else float((val - lo) / span)

    remaining: list[tuple[str, float, float]] = [
        (mid, float(sc), _norm_rel(float(sc))) for mid, sc in ranked_candidates
    ]
    selected: list[DiversifiedSelection] = []
    selected_vecs: list[np.ndarray] = []

    while remaining and len(selected) < top_k:
        best_idx = -1
        best_mmr = -float("inf")
        best_max_sim: float | None = None
        best_has_emb = False

        for idx, (mid, _raw_sc, norm_sc) in enumerate(remaining):
            vec = validated_vecs.get(mid)
            has_emb = vec is not None
            max_sim: float | None = None
            if vec is not None and selected_vecs:
                sims = [float(np.dot(vec, sel_v)) for sel_v in selected_vecs]
                max_sim = max(sims)
            penalty = (1.0 - lambda_param) * (max_sim if max_sim is not None else 0.0)
            mmr_val = (lambda_param * norm_sc) - penalty

            if mmr_val > best_mmr + 1e-12:
                best_mmr = mmr_val
                best_idx = idx
                best_max_sim = max_sim
                best_has_emb = has_emb

        chosen_mid, chosen_raw, _ = remaining.pop(best_idx)
        chosen_vec = validated_vecs.get(chosen_mid)
        if chosen_vec is not None:
            selected_vecs.append(chosen_vec)
        selected.append(
            DiversifiedSelection(
                media_asset_id=chosen_mid,
                relevance_score=chosen_raw,
                mmr_score=float(best_mmr),
                max_similarity_to_selected=best_max_sim,
                has_embedding=best_has_emb,
            )
        )

    return selected
