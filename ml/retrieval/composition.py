"""Compositional multimodal embedding arithmetic, score fusion, and concept scoring."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from backend.app.core.exceptions import ValidationAppError
from ml.embeddings.math import EmbeddingMathError, validate_embedding_array
from ml.retrieval.validation import validate_vectors_for_index

CompositionStrategyType = Literal[
    "weighted_embedding",
    "score_fusion",
    "text_difference",
    "context_aware",
    "spatial",
]


@dataclass(frozen=True)
class ComposedEmbeddingResult:
    """Validated normalized Float32 query vector produced by compositional fusion."""

    vector: np.ndarray
    raw_norm: float
    alpha: float
    beta: float
    strategy: str
    formula: str
    delta_norm: float | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ConceptScoreEvidence:
    """Per-concept semantic alignment scores separating positive support and soft penalties."""

    positive_scores: dict[str, float]
    negative_scores: dict[str, float]
    positive_mean: float
    negative_penalty_raw: float
    weighted_negative_penalty: float
    net_adjustment: float


def validate_fusion_weight(weight: float, *, name: str) -> float:
    """Ensure fusion or penalty weights are real, finite, and non-negative."""
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValidationAppError(f"Weight '{name}' must be numeric.")
    val = float(weight)
    if not math.isfinite(val):
        raise ValidationAppError(f"Weight '{name}' must be finite (got {weight}).")
    if val < 0.0:
        raise ValidationAppError(f"Weight '{name}' must be non-negative (got {weight}).")
    return val


def _normalize_float64_raw(
    raw_f64: np.ndarray,
    *,
    near_zero_eps: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """Check finite non-zero norm before casting back to contiguous unit-norm Float32."""
    if not np.all(np.isfinite(raw_f64)):
        raise ValidationAppError(
            "Composed embedding produced non-finite values.",
            error_code="non_finite_composed_vector",
        )
    raw_norm = float(np.linalg.norm(raw_f64))
    if not math.isfinite(raw_norm) or raw_norm <= near_zero_eps:
        raise ValidationAppError(
            "Composed vector norm is near zero; opposing vectors or zero weights cancel out.",
            error_code="near_zero_composed_norm",
        )
    unit = np.ascontiguousarray((raw_f64 / raw_norm).astype(np.float32), dtype=np.float32)
    return unit, raw_norm


def compose_weighted_embedding(
    image_vector: np.ndarray | None,
    text_vector: np.ndarray | None,
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    expected_dim: int | None = None,
    norm_tol: float = 1e-3,
    near_zero_eps: float = 1e-6,
) -> ComposedEmbeddingResult:
    """Compute q = normalize(alpha * v + beta * t) with boundary and cancellation checks.

    Under L2-normalized candidate embeddings `c` and non-negative weights, ranking by
    `dot(q, c)` is strictly monotonic with score-level fusion `alpha * dot(v, c) + beta * dot(t, c)`
    up to the candidate-independent scalar denominator `||alpha * v + beta * t||_2`.
    """
    w_img = validate_fusion_weight(alpha, name="alpha")
    w_txt = validate_fusion_weight(beta, name="beta")
    if w_img == 0.0 and w_txt == 0.0:
        raise ValidationAppError("At least one of image_weight or text_weight must be > 0.0.")

    if w_img > 0.0 and image_vector is None:
        raise ValidationAppError("image_vector is required when image_weight > 0.0.")
    if w_txt > 0.0 and text_vector is None:
        raise ValidationAppError("text_vector is required when text_weight > 0.0.")

    resolved_dim = expected_dim
    v_f64: np.ndarray | None = None
    t_f64: np.ndarray | None = None

    if image_vector is not None:
        v = validate_vectors_for_index(
            image_vector,
            expected_dim=resolved_dim if resolved_dim is not None else len(image_vector),
            allow_batch=False,
            norm_tol=norm_tol,
        )
        resolved_dim = int(v.shape[0])
        v_f64 = v.astype(np.float64)

    if text_vector is not None:
        t = validate_vectors_for_index(
            text_vector,
            expected_dim=resolved_dim if resolved_dim is not None else len(text_vector),
            allow_batch=False,
            norm_tol=norm_tol,
        )
        resolved_dim = int(t.shape[0])
        t_f64 = t.astype(np.float64)

    assert resolved_dim is not None and resolved_dim > 0
    raw = np.zeros((resolved_dim,), dtype=np.float64)
    if w_img > 0.0 and v_f64 is not None:
        raw += w_img * v_f64
    if w_txt > 0.0 and t_f64 is not None:
        raw += w_txt * t_f64

    unit, raw_norm = _normalize_float64_raw(raw, near_zero_eps=near_zero_eps)
    return ComposedEmbeddingResult(
        vector=unit,
        raw_norm=raw_norm,
        alpha=w_img,
        beta=w_txt,
        strategy="weighted_embedding",
        formula="normalize(alpha * v + beta * t)",
        notes=(
            "Zero-shot linear vector composition does not guarantee compositional syntax or "
            "attribute disentanglement.",
        ),
    )


def compose_text_difference_embedding(
    image_vector: np.ndarray,
    source_text_vector: np.ndarray,
    target_text_vector: np.ndarray,
    *,
    lam: float = 1.0,
    expected_dim: int | None = None,
    norm_tol: float = 1e-3,
    near_zero_eps: float = 1e-6,
) -> ComposedEmbeddingResult:
    """Compute experimental delta vector q = normalize(v + lam * (t_target - t_source)).

    Note: Vector offset arithmetic in dual-encoder CLIP space is an experimental baseline and
    does not guarantee isolated attribute swapping without altering background correlations.
    """
    w_lam = validate_fusion_weight(lam, name="text_diff_lambda")
    dim_ref = expected_dim if expected_dim is not None else len(image_vector)
    v = validate_vectors_for_index(
        image_vector,
        expected_dim=dim_ref,
        allow_batch=False,
        norm_tol=norm_tol,
    )
    t_src = validate_vectors_for_index(
        source_text_vector,
        expected_dim=dim_ref,
        allow_batch=False,
        norm_tol=norm_tol,
    )
    t_tgt = validate_vectors_for_index(
        target_text_vector,
        expected_dim=dim_ref,
        allow_batch=False,
        norm_tol=norm_tol,
    )

    delta = t_tgt.astype(np.float64) - t_src.astype(np.float64)
    delta_norm = float(np.linalg.norm(delta))
    raw = v.astype(np.float64) + w_lam * delta
    unit, raw_norm = _normalize_float64_raw(raw, near_zero_eps=near_zero_eps)

    notes = [
        "Experimental text-difference vector arithmetic (v + lambda * (t_target - t_source)); "
        "attribute disentanglement is not guaranteed."
    ]
    if delta_norm <= 1e-4:
        notes.append(
            "Source and target descriptions have nearly identical CLIP embeddings "
            "(delta_norm <= 1e-4); output stays close to the reference image embedding."
        )

    return ComposedEmbeddingResult(
        vector=unit,
        raw_norm=raw_norm,
        alpha=1.0,
        beta=w_lam,
        strategy="text_difference",
        formula="normalize(v + lambda * (t_target - t_source))",
        delta_norm=delta_norm,
        notes=tuple(notes),
    )


def compute_score_level_fusion(
    image_vector: np.ndarray | None,
    text_vector: np.ndarray | None,
    candidate_matrix: np.ndarray,
    *,
    alpha: float = 0.5,
    beta: float = 0.5,
    expected_dim: int | None = None,
    norm_tol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, float]:
    """Evaluate weighted score fusion alpha * sim(v, c) + beta * sim(t, c) over candidates.

    Returns `(fused_scores, image_sims, text_sims, scaling_factor)` where `scaling_factor` equals
    `||alpha * v + beta * t||_2` whenever `> 0`, demonstrating exact ranking equivalence with
    `compose_weighted_embedding(v, t, alpha=alpha, beta=beta)`.
    """
    w_img = validate_fusion_weight(alpha, name="alpha")
    w_txt = validate_fusion_weight(beta, name="beta")
    if w_img == 0.0 and w_txt == 0.0:
        raise ValidationAppError("At least one of image_weight or text_weight must be > 0.0.")

    if candidate_matrix.ndim != 2 or candidate_matrix.shape[0] == 0:
        raise ValidationAppError("candidate_matrix must be a non-empty 2D Float32 array.")
    dim = expected_dim if expected_dim is not None else int(candidate_matrix.shape[1])

    try:
        c_mat = validate_embedding_array(
            candidate_matrix,
            expected_dim=dim,
            allow_batch=True,
            require_finite=True,
            require_non_zero=True,
        )
    except EmbeddingMathError as exc:
        raise ValidationAppError(str(exc), error_code="invalid_index_vector") from exc

    img_sims: np.ndarray | None = None
    txt_sims: np.ndarray | None = None
    combined = np.zeros((c_mat.shape[0],), dtype=np.float64)
    raw_query = np.zeros((dim,), dtype=np.float64)

    if image_vector is not None and w_img > 0.0:
        v = validate_vectors_for_index(
            image_vector, expected_dim=dim, allow_batch=False, norm_tol=norm_tol
        )
        img_sims = np.clip(np.matmul(c_mat, v), -1.0, 1.0).astype(np.float32)
        combined += w_img * img_sims.astype(np.float64)
        raw_query += w_img * v.astype(np.float64)
    elif image_vector is not None:
        v = validate_vectors_for_index(
            image_vector, expected_dim=dim, allow_batch=False, norm_tol=norm_tol
        )
        img_sims = np.clip(np.matmul(c_mat, v), -1.0, 1.0).astype(np.float32)

    if text_vector is not None and w_txt > 0.0:
        t = validate_vectors_for_index(
            text_vector, expected_dim=dim, allow_batch=False, norm_tol=norm_tol
        )
        txt_sims = np.clip(np.matmul(c_mat, t), -1.0, 1.0).astype(np.float32)
        combined += w_txt * txt_sims.astype(np.float64)
        raw_query += w_txt * t.astype(np.float64)
    elif text_vector is not None:
        t = validate_vectors_for_index(
            text_vector, expected_dim=dim, allow_batch=False, norm_tol=norm_tol
        )
        txt_sims = np.clip(np.matmul(c_mat, t), -1.0, 1.0).astype(np.float32)

    scaling_factor = float(np.linalg.norm(raw_query))
    return combined.astype(np.float32), img_sims, txt_sims, scaling_factor


def score_positive_negative_concepts(
    candidate_global_vector: np.ndarray | None,
    candidate_region_vectors: Sequence[np.ndarray],
    *,
    positive_concepts: Mapping[str, np.ndarray],
    negative_concepts: Mapping[str, np.ndarray],
    global_weight: float = 0.4,
    region_weight: float = 0.6,
    negative_weight: float = 0.35,
) -> ConceptScoreEvidence:
    """Compute positive concept support and soft negative-concept penalty.

    Never claim logical negation: CLIP cosine scores reflect visual/textual alignment, not absence.

    For positive concepts, both global similarity and max matched-region similarity are blended
    using normalized `(global_weight, region_weight)` when both domains exist. Negative concepts
    take the max positive hinge similarity across global and region views to detect visible unwanted
    elements while keeping detector-class exclusions separate.
    """
    wg = validate_fusion_weight(global_weight, name="global_weight")
    wr = validate_fusion_weight(region_weight, name="region_weight")
    wn = validate_fusion_weight(negative_weight, name="negative_weight")

    region_mat: np.ndarray | None = (
        np.ascontiguousarray(np.stack(candidate_region_vectors, axis=0), dtype=np.float32)
        if candidate_region_vectors
        else None
    )

    pos_scores: dict[str, float] = {}
    for label, c_vec in positive_concepts.items():
        g_sim = (
            float(np.clip(np.dot(c_vec, candidate_global_vector), -1.0, 1.0))
            if candidate_global_vector is not None
            else None
        )
        r_sim = (
            float(np.max(np.clip(np.matmul(region_mat, c_vec), -1.0, 1.0)))
            if region_mat is not None
            else None
        )
        if g_sim is not None and r_sim is not None:
            denom = wg + wr
            score = ((wg * g_sim + wr * r_sim) / denom) if denom > 0.0 else max(g_sim, r_sim)
        elif r_sim is not None:
            score = r_sim
        elif g_sim is not None:
            score = g_sim
        else:
            score = 0.0
        pos_scores[label] = round(score, 6)

    neg_scores: dict[str, float] = {}
    for label, n_vec in negative_concepts.items():
        candidates_sim: list[float] = []
        if candidate_global_vector is not None:
            candidates_sim.append(float(np.clip(np.dot(n_vec, candidate_global_vector), -1.0, 1.0)))
        if region_mat is not None:
            candidates_sim.append(float(np.max(np.clip(np.matmul(region_mat, n_vec), -1.0, 1.0))))
        raw_max = max(candidates_sim) if candidates_sim else 0.0
        neg_scores[label] = round(raw_max, 6)

    pos_mean = round(sum(pos_scores.values()) / len(pos_scores), 6) if pos_scores else 0.0
    neg_raw = (
        round(sum(max(0.0, s) for s in neg_scores.values()) / len(neg_scores), 6)
        if neg_scores
        else 0.0
    )
    weighted_neg = round(wn * neg_raw, 6)
    net = round(pos_mean - weighted_neg, 6)

    return ConceptScoreEvidence(
        positive_scores=pos_scores,
        negative_scores=neg_scores,
        positive_mean=pos_mean,
        negative_penalty_raw=neg_raw,
        weighted_negative_penalty=weighted_neg,
        net_adjustment=net,
    )
