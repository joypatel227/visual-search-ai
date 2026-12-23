"""Contrastive and metric-learning losses for Phase 10 adaptation."""

from ml.training.losses.contrastive import (
    cosine_embedding_target_loss,
    embedding_preservation_loss,
    multi_positive_contrastive_loss,
    pair_margin_ranking_loss,
    symmetric_clip_infonce_loss,
    triplet_margin_loss,
)

__all__ = [
    "cosine_embedding_target_loss",
    "embedding_preservation_loss",
    "multi_positive_contrastive_loss",
    "pair_margin_ranking_loss",
    "symmetric_clip_infonce_loss",
    "triplet_margin_loss",
]
