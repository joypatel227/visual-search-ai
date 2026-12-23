"""Offline hard-negative candidate mining strictly scoped to training partitions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from ml.training.datasets.manifest import TrainingSampleRecord

MiningStrategyType = Literal["top_k_similarity", "semi_hard_band"]


@dataclass(frozen=True)
class HardNegativeCandidate:
    """Candidate hard negative requiring manual review before promotion to verified label."""

    anchor_sample_id: str
    anchor_image_id: str
    anchor_caption: str
    candidate_image_id: str
    candidate_caption: str
    similarity_score: float
    mining_strategy: MiningStrategyType
    reason: str
    annotation_status: Literal["auto_candidate"] = "auto_candidate"
    requires_manual_review: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mine_hard_negatives_offline(
    *,
    samples: Sequence[TrainingSampleRecord],
    image_embeddings_by_id: Mapping[str, np.ndarray],
    text_embeddings_by_sample_id: Mapping[str, np.ndarray] | None = None,
    strategy: MiningStrategyType = "semi_hard_band",
    top_k_per_anchor: int = 3,
    min_similarity: float = 0.15,
    max_similarity: float = 0.92,
    exclude_positive_similarity_margin: float = 0.02,
) -> list[HardNegativeCandidate]:
    """Mine high-similarity training candidates strictly without false positives or test leakage.

    Enforces:
    1. Only `split == 'train'` samples enter the anchor or candidate pool (never val/test).
    2. False-negative protection: excludes identical `image_id`, `image_sha256`,
       `duplicate_group`, `semantic_group`, identical normalized captions, and existing pairs.
    3. Semi-hard protection: excludes near-ceiling similarity items that likely represent
       unlabeled true matches (>= anchor_pos_sim - margin when text embeddings provided).
    4. All mined items retain `annotation_status='auto_candidate'` (`requires_manual_review=True`).
    """
    train_samples = [s for s in samples if s.split == "train"]
    if len(train_samples) < 2:
        return []

    # Build deduplicated candidate bank indexed strictly within train partition
    bank_samples: list[TrainingSampleRecord] = []
    bank_vecs: list[np.ndarray] = []
    seen_img_ids: set[str] = set()
    for cand in train_samples:
        if cand.image_id in seen_img_ids:
            continue
        vec = image_embeddings_by_id.get(cand.image_id)
        if vec is None:
            continue
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8 or not np.all(np.isfinite(vec)):
            continue
        seen_img_ids.add(cand.image_id)
        bank_samples.append(cand)
        bank_vecs.append((vec / norm).astype(np.float32))

    if len(bank_samples) < 2:
        return []
    mat = np.stack(bank_vecs, axis=0)

    results: list[HardNegativeCandidate] = []
    for anchor in train_samples:
        a_img = image_embeddings_by_id.get(anchor.image_id)
        if a_img is None:
            continue
        a_txt = (
            text_embeddings_by_sample_id.get(anchor.sample_id)
            if text_embeddings_by_sample_id is not None
            else None
        )
        q_vec = a_txt if a_txt is not None else a_img
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm <= 1e-8:
            continue
        q_u = (q_vec / q_norm).astype(np.float32)

        pos_ceil = float(np.dot(q_u, (a_img / max(float(np.linalg.norm(a_img)), 1e-8))))
        sims = mat @ q_u

        scored_cands: list[tuple[float, TrainingSampleRecord]] = []
        a_sem = anchor.semantic_group.strip().lower()
        a_dup = anchor.duplicate_group.strip().lower()
        a_cap = anchor.positive_caption.strip().lower()
        known_pos_caps = {a_cap, *(c.strip().lower() for c in anchor.alternative_positive_captions)}

        for idx, cand in enumerate(bank_samples):
            # False-negative & duplicate exclusions
            if cand.image_id == anchor.image_id:
                continue
            if cand.image_sha256 == anchor.image_sha256:
                continue
            if a_dup and cand.duplicate_group.strip().lower() == a_dup:
                continue
            if a_sem and cand.semantic_group.strip().lower() == a_sem:
                continue
            if cand.positive_caption.strip().lower() in known_pos_caps:
                continue

            sim = float(sims[idx])
            if sim < min_similarity or sim > max_similarity:
                continue
            if (
                strategy == "semi_hard_band"
                and a_txt is not None
                and sim > (pos_ceil - exclude_positive_similarity_margin)
            ):
                continue
            scored_cands.append((sim, cand))

        scored_cands.sort(key=lambda pair: (-pair[0], pair[1].image_id))
        for sim, cand in scored_cands[: max(1, top_k_per_anchor)]:
            results.append(
                HardNegativeCandidate(
                    anchor_sample_id=anchor.sample_id,
                    anchor_image_id=anchor.image_id,
                    anchor_caption=anchor.positive_caption,
                    candidate_image_id=cand.image_id,
                    candidate_caption=cand.positive_caption,
                    similarity_score=round(sim, 6),
                    mining_strategy=strategy,
                    reason=(
                        f"High similarity ({sim:.4f}) outside anchor semantic/duplicate group; "
                        "flagged strictly for human review before negative labeling."
                    ),
                )
            )
    return results
