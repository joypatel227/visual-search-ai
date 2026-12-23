"""Leakage-preventing reproducible dev/val/test dataset splits and integrity auditing."""

from __future__ import annotations

import hashlib
import random
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, UnidentifiedImageError

from ml.evaluation.datasets.manifest import (
    EvalMediaRecord,
    EvalQueryRecord,
    EvaluationDatasetManifest,
    SplitName,
)

SplitProtocolType = Literal["unseen_media_split", "fixed_corpus_query_split"]


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def compute_tiny_visual_signature(image_path: Path) -> np.ndarray | None:
    """Compute a normalized 16x16 grayscale vector purely for duplicate/near-dup grouping."""
    try:
        with Image.open(image_path) as im:
            gray = im.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32).reshape(-1)
            arr = arr - float(arr.mean())
            norm = float(np.linalg.norm(arr))
            if norm <= 1e-6:
                return None
            return (arr / norm).astype(np.float32)
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def find_near_duplicate_media_pairs(
    media: list[EvalMediaRecord],
    *,
    media_root: Path | None = None,
    cosine_threshold: float = 0.985,
) -> list[tuple[str, str, float, str]]:
    """Detect exact SHA-256 duplicates and optional near-duplicate image pairs."""
    pairs: list[tuple[str, str, float, str]] = []
    by_sha: dict[str, list[str]] = {}
    for m in media:
        by_sha.setdefault(m.sha256_hash, []).append(m.media_id)
    for sha, mids in sorted(by_sha.items()):
        if len(mids) >= 2:
            anchor = mids[0]
            for other in mids[1:]:
                pairs.append((anchor, other, 1.0, f"exact_sha256:{sha[:12]}"))

    if media_root is not None:
        sigs: list[tuple[str, np.ndarray]] = []
        for m in media:
            if m.media_type != "image":
                continue
            fp = media_root / m.relative_path
            if fp.is_file():
                sig = compute_tiny_visual_signature(fp)
                if sig is not None:
                    sigs.append((m.media_id, sig))
        for i in range(len(sigs)):
            id_a, va = sigs[i]
            for j in range(i + 1, len(sigs)):
                id_b, vb = sigs[j]
                sim = float(np.dot(va, vb))
                if sim >= cosine_threshold:
                    pairs.append((id_a, id_b, round(sim, 6), "visual_16x16_near_dup"))
    return pairs


def _allocate_groups_to_splits(
    groups: list[list[str]],
    *,
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, SplitName]:
    r_dev, r_val, r_test = ratios
    if abs((r_dev + r_val + r_test) - 1.0) > 1e-6 or min(ratios) < 0.0:
        raise ValueError("Split ratios (dev, val, test) must be non-negative and sum to 1.0.")

    rng = random.Random(seed)
    ordered_groups = [sorted(g) for g in groups]
    ordered_groups.sort(key=lambda g: g[0])
    rng.shuffle(ordered_groups)

    total_items = sum(len(g) for g in ordered_groups)
    targets = {
        "dev": total_items * r_dev,
        "val": total_items * r_val,
        "test": total_items * r_test,
    }
    counts = {"dev": 0, "val": 0, "test": 0}
    assignment: dict[str, SplitName] = {}

    split_names: tuple[SplitName, ...] = ("dev", "val", "test")
    # Place largest groups first cleanly while tracking proportional deficits
    for g in sorted(ordered_groups, key=lambda x: (-len(x), x[0])):
        candidates: list[tuple[float, str]] = []
        for sname in split_names:
            if targets[sname] <= 0.0 and counts[sname] >= 0:
                continue
            deficit = targets[sname] - counts[sname]
            candidates.append((deficit, sname))
        if not candidates:
            chosen: SplitName = "dev"
        else:
            candidates.sort(key=lambda item: (-item[0], item[1]))
            chosen = candidates[0][1]  # type: ignore[assignment]
        counts[chosen] += len(g)
        for item_id in g:
            assignment[item_id] = chosen
    return assignment


def create_reproducible_splits(
    manifest: EvaluationDatasetManifest,
    *,
    protocol: SplitProtocolType = "fixed_corpus_query_split",
    ratios: tuple[float, float, float] = (0.4, 0.3, 0.3),
    seed: int = 42,
    media_root: Path | None = None,
    group_by_collection: bool = True,
    near_dup_threshold: float = 0.985,
) -> EvaluationDatasetManifest:
    """Assign deterministic dev/val/test partitions guarding against duplicate & group leakage."""
    media_ids = [m.media_id for m in manifest.media]
    uf = _UnionFind(media_ids)

    # Group by identical SHA-256 and optional collection_group / source video / near-dups
    by_sha: dict[str, list[str]] = {}
    by_col: dict[str, list[str]] = {}
    for m in manifest.media:
        by_sha.setdefault(m.sha256_hash, []).append(m.media_id)
        if group_by_collection and m.collection_group and m.collection_group != "default":
            by_col.setdefault(m.collection_group, []).append(m.media_id)

    for ids in list(by_sha.values()) + list(by_col.values()):
        for other in ids[1:]:
            uf.union(ids[0], other)

    for id_a, id_b, _sim, kind in find_near_duplicate_media_pairs(
        manifest.media, media_root=media_root, cosine_threshold=near_dup_threshold
    ):
        if kind != "exact_sha256":
            uf.union(id_a, id_b)

    media_groups_map: dict[str, list[str]] = {}
    for mid in media_ids:
        media_groups_map.setdefault(uf.find(mid), []).append(mid)

    if protocol == "unseen_media_split":
        media_split_by_id = _allocate_groups_to_splits(
            list(media_groups_map.values()), ratios=ratios, seed=seed
        )
        new_media = [replace(m, split=media_split_by_id[m.media_id]) for m in manifest.media]

        # Bind queries strictly to referenced/relevant media split; drop cross-split links
        new_queries: list[EvalQueryRecord] = []
        for q in manifest.queries:
            anchor_ids = list(q.relevant_media_ids)
            if q.reference_media_id:
                anchor_ids.append(q.reference_media_id)
            if anchor_ids:
                # Assign query to majority/first relevant split & filter cross-split targets
                target_split = media_split_by_id.get(anchor_ids[0], "dev")
                kept_rel = tuple(
                    mid
                    for mid in q.relevant_media_ids
                    if media_split_by_id.get(mid) == target_split
                )
                kept_graded = {
                    mid: val
                    for mid, val in q.graded_relevance.items()
                    if media_split_by_id.get(mid) == target_split
                }
                kept_hn = tuple(
                    mid
                    for mid in q.hard_negative_media_ids
                    if media_split_by_id.get(mid) == target_split
                )
                new_queries.append(
                    replace(
                        q,
                        split=target_split,
                        relevant_media_ids=kept_rel,
                        graded_relevance=kept_graded,
                        hard_negative_media_ids=kept_hn,
                    )
                )
            else:
                # Unanchored no-match queries allocate deterministically by paraphrase_group hash
                pg_key = q.paraphrase_group or q.query_id
                h_int = int(hashlib.sha256(f"{seed}:{pg_key}".encode()).hexdigest()[:8], 16)
                u = h_int / float(0xFFFFFFFF)
                sp: SplitName = (
                    "dev" if u < ratios[0] else ("val" if u < ratios[0] + ratios[1] else "test")
                )
                new_queries.append(replace(q, split=sp))
    elif protocol == "fixed_corpus_query_split":
        # Shared indexed corpus across splits; strictly partition queries by paraphrase_group
        new_media = [replace(m, split="dev") for m in manifest.media]
        q_groups_map: dict[str, list[str]] = {}
        for q in manifest.queries:
            pg = q.paraphrase_group or q.query_id
            q_groups_map.setdefault(pg, []).append(q.query_id)
        q_split_by_id = _allocate_groups_to_splits(
            list(q_groups_map.values()), ratios=ratios, seed=seed
        )
        new_queries = [replace(q, split=q_split_by_id[q.query_id]) for q in manifest.queries]
    else:
        raise ValueError(f"Unsupported split protocol: '{protocol}'.")

    return replace(
        manifest,
        media=new_media,
        queries=new_queries,
        split_protocol=protocol,
    )


def validate_split_leakage(
    manifest: EvaluationDatasetManifest,
    *,
    media_root: Path | None = None,
) -> tuple[bool, list[str]]:
    """Audit splits for duplicate checksums, paraphrase leakage, & cross-split unseen leakage."""
    issues: list[str] = []

    # 1. Paraphrase groups must NEVER span multiple query splits
    pg_splits: dict[str, set[str]] = {}
    for q in manifest.queries:
        if q.paraphrase_group:
            pg_splits.setdefault(q.paraphrase_group, set()).add(q.split)
    for pg, sps in sorted(pg_splits.items()):
        if len(sps) > 1:
            issues.append(f"Paraphrase group '{pg}' leaks across query splits {sorted(sps)}.")

    if manifest.split_protocol == "unseen_media_split":
        sha_splits: dict[str, set[str]] = {}
        col_splits: dict[str, set[str]] = {}
        media_split_map: dict[str, str] = {}
        for m in manifest.media:
            media_split_map[m.media_id] = m.split
            sha_splits.setdefault(m.sha256_hash, set()).add(m.split)
            if m.collection_group and m.collection_group != "default":
                col_splits.setdefault(m.collection_group, set()).add(m.split)

        for sha, sps in sorted(sha_splits.items()):
            if len(sps) > 1:
                issues.append(
                    f"Identical SHA-256 {sha[:12]} leaks across media splits {sorted(sps)}."
                )
        for col, sps in sorted(col_splits.items()):
            if len(sps) > 1:
                issues.append(f"Collection group '{col}' spans splits {sorted(sps)}.")
        for id_a, id_b, sim, kind in find_near_duplicate_media_pairs(
            manifest.media, media_root=media_root
        ):
            if media_split_map.get(id_a) != media_split_map.get(id_b):
                issues.append(
                    f"Duplicate/near-duplicate pair ({id_a}, {id_b}, sim={sim}, {kind}) "
                    "spans different media splits."
                )
        for q in manifest.queries:
            for mid in q.relevant_media_ids:
                if media_split_map.get(mid) != q.split:
                    issues.append(
                        f"Query '{q.query_id}' (split={q.split}) references media '{mid}' "
                        f"in split={media_split_map.get(mid)}."
                    )

    return len(issues) == 0, issues
