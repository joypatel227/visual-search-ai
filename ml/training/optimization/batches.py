"""Deterministic training batch sampler and multi-positive contrast mask builder.

Note on Gradient Accumulation:
Gradient accumulation scales the effective optimizer update step count (`batch_size * accum_steps`),
reducing optimization variance on tight CPU/VRAM budgets. However, InfoNCE negative pairs remain
strictly bounded within each individual micro-batch (`batch_size`); gradient accumulation does NOT
automatically create cross-microbatch negative comparisons unless explicit momentum/bank queues or
cached contrastive negatives are used.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from ml.training.datasets.manifest import PreparedTrainingPair


@dataclass(frozen=True)
class EmbeddingBatch:
    """Bounded mini-batch of paired embeddings, multi-positive mask, & optional hard negatives."""

    pair_ids: tuple[str, ...]
    image_vectors: torch.Tensor  # [B, D] Float32
    text_vectors: torch.Tensor  # [B, D] Float32
    positive_mask: torch.Tensor  # [B, B] Float32 multi-positive indicator
    hard_negative_image_vectors: torch.Tensor | None  # [M, D] Float32 or None


class DeterministicPairBatchSampler:
    """Reproducible seeded batch generator over precomputed image & text embeddings."""

    def __init__(
        self,
        *,
        pairs: Sequence[PreparedTrainingPair],
        image_embeddings: Mapping[str, np.ndarray],
        text_embeddings: Mapping[str, np.ndarray],
        batch_size: int = 16,
        seed: int = 42,
        shuffle: bool = True,
    ) -> None:
        self.pairs = [
            p for p in pairs if p.image_id in image_embeddings and p.pair_id in text_embeddings
        ]
        self.image_embeddings = image_embeddings
        self.text_embeddings = text_embeddings
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.shuffle = bool(shuffle)

    def __len__(self) -> int:
        if not self.pairs:
            return 0
        return (len(self.pairs) + self.batch_size - 1) // self.batch_size

    def iter_epoch(self, *, epoch: int) -> Iterator[EmbeddingBatch]:
        """Yield deterministic seeded mini-batches with exact multi-positive masks."""
        ordered = list(self.pairs)
        if self.shuffle:
            rng = random.Random(self.seed + epoch * 9973)
            rng.shuffle(ordered)

        for start in range(0, len(ordered), self.batch_size):
            chunk = ordered[start : start + self.batch_size]
            bsz = len(chunk)
            img_mat = np.stack([self.image_embeddings[p.image_id] for p in chunk], axis=0)
            txt_mat = np.stack([self.text_embeddings[p.pair_id] for p in chunk], axis=0)

            # Build true multi-positive mask: match if same image_sha256 OR same semantic_group
            mask = torch.zeros((bsz, bsz), dtype=torch.float32)
            for i in range(bsz):
                pi = chunk[i]
                for j in range(bsz):
                    pj = chunk[j]
                    if (
                        pi.image_sha256 == pj.image_sha256
                        or pi.image_id == pj.image_id
                        or (pi.semantic_group and pi.semantic_group == pj.semantic_group)
                    ):
                        mask[i, j] = 1.0

            # Collect hard negative images referenced inside this chunk not matched positively
            chunk_pos_imgs = {p.image_id for p in chunk}
            hn_ids: list[str] = []
            seen_hn: set[str] = set()
            for p in chunk:
                for hn in p.hard_negative_image_ids:
                    if (
                        hn in self.image_embeddings
                        and hn not in chunk_pos_imgs
                        and hn not in seen_hn
                    ):
                        seen_hn.add(hn)
                        hn_ids.append(hn)
            hn_tensor = (
                torch.from_numpy(
                    np.stack([self.image_embeddings[h] for h in hn_ids[:bsz]], axis=0).astype(
                        np.float32
                    )
                )
                if hn_ids
                else None
            )

            yield EmbeddingBatch(
                pair_ids=tuple(p.pair_id for p in chunk),
                image_vectors=torch.from_numpy(np.ascontiguousarray(img_mat, dtype=np.float32)),
                text_vectors=torch.from_numpy(np.ascontiguousarray(txt_mat, dtype=np.float32)),
                positive_mask=mask,
                hard_negative_image_vectors=hn_tensor,
            )
