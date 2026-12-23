"""Exact SHA-256 and optional embedding near-duplicate suppression."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ml.embeddings.math import validate_embedding_array


@dataclass(frozen=True)
class DeduplicatedCandidate:
    """Representative candidate kept after exact/near-duplicate suppression."""

    media_asset_id: str
    score: float
    sha256_hash: str
    collapsed_duplicate_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeduplicationOutcome:
    """Complete result with suppressed counts for duplicate-rate evaluation."""

    kept: list[DeduplicatedCandidate]
    exact_duplicates_suppressed: int
    near_duplicates_suppressed: int
    groups_by_representative: dict[str, tuple[str, ...]] = field(default_factory=dict)


def suppress_duplicates(
    ranked_items: Sequence[tuple[str, float, str]],
    *,
    embeddings_by_id: Mapping[str, np.ndarray] | None = None,
    enable_near_duplicate_suppression: bool = False,
    near_duplicate_threshold: float = 0.97,
    exclude_media_ids: set[str] | None = None,
) -> DeduplicationOutcome:
    """Suppress exact SHA-256 duplicates and optional cosine near-duplicates cleanly.

    ``ranked_items`` is a sequence of ``(media_asset_id, score, sha256_hash)`` ordered
    descending by preference. Exact checksum collisions and explicit exclusions are always
    suppressed; near-duplicates (>= ``near_duplicate_threshold``) are collapsed only when
    explicitly enabled so visually similar distinct results are not silently dropped.
    """
    if not (0.50 <= near_duplicate_threshold <= 1.0):
        raise ValueError("near_duplicate_threshold must be between 0.50 and 1.0.")

    seen_media: set[str] = set()
    seen_sha_rep: dict[str, str] = {}
    kept_vecs: list[tuple[str, np.ndarray]] = []
    groups: dict[str, list[str]] = {}
    kept_entries: list[tuple[str, float, str]] = []
    exact_suppressed = 0
    near_suppressed = 0
    excluded = exclude_media_ids or set()

    validated_embs: dict[str, np.ndarray] = {}
    if enable_near_duplicate_suppression and embeddings_by_id:
        for mid, vec in embeddings_by_id.items():
            validated_embs[mid] = validate_embedding_array(
                vec, allow_batch=False, require_finite=True
            )

    for media_id, score, sha in ranked_items:
        if media_id in excluded:
            continue
        if media_id in seen_media:
            exact_suppressed += 1
            continue
        seen_media.add(media_id)

        if sha and sha in seen_sha_rep:
            rep = seen_sha_rep[sha]
            groups.setdefault(rep, []).append(media_id)
            exact_suppressed += 1
            continue

        if enable_near_duplicate_suppression and media_id in validated_embs and kept_vecs:
            cand_vec = validated_embs[media_id]
            matched_rep: str | None = None
            for rep_id, rep_vec in kept_vecs:
                if cand_vec.shape != rep_vec.shape:
                    continue
                sim = float(np.dot(cand_vec, rep_vec))
                if sim >= near_duplicate_threshold:
                    matched_rep = rep_id
                    break
            if matched_rep is not None:
                groups.setdefault(matched_rep, []).append(media_id)
                near_suppressed += 1
                continue

        if sha:
            seen_sha_rep[sha] = media_id
        if media_id in validated_embs:
            kept_vecs.append((media_id, validated_embs[media_id]))
        kept_entries.append((media_id, float(score), sha))

    kept_out = [
        DeduplicatedCandidate(
            media_asset_id=mid,
            score=sc,
            sha256_hash=sh,
            collapsed_duplicate_ids=tuple(groups.get(mid, ())),
        )
        for mid, sc, sh in kept_entries
    ]
    return DeduplicationOutcome(
        kept=kept_out,
        exact_duplicates_suppressed=exact_suppressed,
        near_duplicates_suppressed=near_suppressed,
        groups_by_representative={mid: tuple(dups) for mid, dups in groups.items()},
    )
