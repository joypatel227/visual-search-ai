"""Numerically stable contrastive and metric-learning objectives for Phase 10."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _ensure_l2_normalized(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=1e-8)


def symmetric_clip_infonce_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    *,
    temperature: float = 0.07,
    positive_mask: torch.Tensor | None = None,
    hard_negative_text_embeddings: torch.Tensor | None = None,
    hard_negative_image_embeddings: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric InfoNCE / multi-positive masked contrastive loss over normalized embeddings.

    When `positive_mask` (`B_img x B_txt` boolean/float tensor) is supplied, multiple
    valid matches within the same batch are jointly rewarded (averaged positive targets)
    rather than incorrectly penalized as negative pairs.
    """
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite.")
    if image_embeddings.ndim != 2 or text_embeddings.ndim != 2:
        raise ValueError("Embeddings must be rank-2 tensors [B, D].")
    if image_embeddings.shape != text_embeddings.shape:
        raise ValueError("Paired image and text batches must share identical [B, D] shape.")

    img_n = _ensure_l2_normalized(image_embeddings)
    txt_n = _ensure_l2_normalized(text_embeddings)
    bsz = img_n.shape[0]
    scale = 1.0 / float(temperature)

    if positive_mask is not None:
        if positive_mask.shape != (bsz, bsz):
            raise ValueError(f"positive_mask must have shape ({bsz}, {bsz}).")
        mask = positive_mask.to(device=img_n.device, dtype=torch.float32)
    else:
        mask = torch.eye(bsz, device=img_n.device, dtype=torch.float32)

    # Ensure every row/col has at least self-diagonal fallback to prevent 0-sum divisions
    diag = torch.eye(bsz, device=img_n.device, dtype=torch.float32)
    mask_i2t = torch.maximum(mask, diag)
    mask_t2i = torch.maximum(mask.T, diag)

    # Optional explicit hard-negative columns appended ONLY as negatives (zeros in positive mask)
    if hard_negative_text_embeddings is not None and hard_negative_text_embeddings.numel() > 0:
        hn_t = _ensure_l2_normalized(hard_negative_text_embeddings)
        txt_bank = torch.cat([txt_n, hn_t], dim=0)
        pad_t = torch.zeros((bsz, hn_t.shape[0]), device=img_n.device, dtype=torch.float32)
        target_i2t = torch.cat([mask_i2t, pad_t], dim=1)
    else:
        txt_bank = txt_n
        target_i2t = mask_i2t

    if hard_negative_image_embeddings is not None and hard_negative_image_embeddings.numel() > 0:
        hn_i = _ensure_l2_normalized(hard_negative_image_embeddings)
        img_bank = torch.cat([img_n, hn_i], dim=0)
        pad_i = torch.zeros((bsz, hn_i.shape[0]), device=txt_n.device, dtype=torch.float32)
        target_t2i = torch.cat([mask_t2i, pad_i], dim=1)
    else:
        img_bank = img_n
        target_t2i = mask_t2i

    logits_i2t = (img_n @ txt_bank.T) * scale
    logits_t2i = (txt_n @ img_bank.T) * scale

    # Log-sum-exp stabilized cross-entropy against normalized multi-positive distributions
    dist_i2t = target_i2t / target_i2t.sum(dim=1, keepdim=True).clamp_min(1e-8)
    dist_t2i = target_t2i / target_t2i.sum(dim=1, keepdim=True).clamp_min(1e-8)

    log_prob_i2t = F.log_softmax(logits_i2t, dim=1)
    log_prob_t2i = F.log_softmax(logits_t2i, dim=1)

    loss_i2t = -(dist_i2t * log_prob_i2t).sum(dim=1).mean()
    loss_t2i = -(dist_t2i * log_prob_t2i).sum(dim=1).mean()
    return 0.5 * (loss_i2t + loss_t2i)


def multi_positive_contrastive_loss(
    query_embeddings: torch.Tensor,
    key_embeddings: torch.Tensor,
    positive_mask: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Asymmetric multi-positive InfoNCE loss using log-sum-exp stability."""
    if query_embeddings.shape[0] != positive_mask.shape[0]:
        raise ValueError("Row count of positive_mask must match query batch size.")
    if key_embeddings.shape[0] != positive_mask.shape[1]:
        raise ValueError("Column count of positive_mask must match key batch size.")
    q_n = _ensure_l2_normalized(query_embeddings)
    k_n = _ensure_l2_normalized(key_embeddings)
    logits = (q_n @ k_n.T) / float(temperature)
    mask = positive_mask.to(device=q_n.device, dtype=torch.float32)
    row_sums = mask.sum(dim=1, keepdim=True)
    valid_rows = (row_sums.squeeze(1) > 0).nonzero(as_tuple=True)[0]
    if valid_rows.numel() == 0:
        return logits.sum() * 0.0
    logits_v = logits[valid_rows]
    mask_v = mask[valid_rows]
    dist_v = mask_v / mask_v.sum(dim=1, keepdim=True)
    return -(dist_v * F.log_softmax(logits_v, dim=1)).sum(dim=1).mean()


def embedding_preservation_loss(
    adapted_embeddings: torch.Tensor,
    base_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Regularize adapted unit embeddings toward frozen base vectors (`1 - cosine`)."""
    a_n = _ensure_l2_normalized(adapted_embeddings)
    b_n = _ensure_l2_normalized(base_embeddings.detach())
    cos = (a_n * b_n).sum(dim=-1)
    return (1.0 - cos).mean()


def triplet_margin_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    *,
    margin: float = 0.2,
    use_cosine_distance: bool = True,
) -> torch.Tensor:
    """Triplet ranking objective with explicit cosine or Euclidean distance."""
    a_n = _ensure_l2_normalized(anchor)
    p_n = _ensure_l2_normalized(positive)
    n_n = _ensure_l2_normalized(negative)
    if use_cosine_distance:
        d_pos = 1.0 - (a_n * p_n).sum(dim=-1)
        d_neg = 1.0 - (a_n * n_n).sum(dim=-1)
        return torch.clamp(d_pos - d_neg + float(margin), min=0.0).mean()
    return F.triplet_margin_loss(a_n, p_n, n_n, margin=float(margin))


def pair_margin_ranking_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    *,
    margin: float = 0.15,
) -> torch.Tensor:
    """Directly enforce cosine(anchor, pos) >= cosine(anchor, neg) + margin."""
    a_n = _ensure_l2_normalized(anchor)
    p_n = _ensure_l2_normalized(positive)
    n_n = _ensure_l2_normalized(negative)
    s_pos = (a_n * p_n).sum(dim=-1)
    s_neg = (a_n * n_n).sum(dim=-1)
    return torch.clamp(float(margin) - (s_pos - s_neg), min=0.0).mean()


def cosine_embedding_target_loss(
    x1: torch.Tensor,
    x2: torch.Tensor,
    targets: torch.Tensor,
    *,
    margin: float = 0.1,
) -> torch.Tensor:
    """PyTorch CosineEmbeddingLoss wrapper (+1 aligned, -1 negative pair)."""
    return F.cosine_embedding_loss(
        _ensure_l2_normalized(x1),
        _ensure_l2_normalized(x2),
        targets.to(device=x1.device, dtype=torch.float32),
        margin=float(margin),
    )
