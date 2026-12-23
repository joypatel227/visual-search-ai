"""Unit tests for Phase 06 schemas, composition math, score equivalence, and spatial geometry."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from backend.app.core.exceptions import ValidationAppError
from backend.app.schemas.compositional import (
    ConceptsSearchRequest,
    ImageCompositionalSearchRequest,
    SpatialCompositionalSearchRequest,
)
from ml.detection.boxes import BoundingBoxValidationError
from ml.embeddings.math import l2_normalize
from ml.retrieval.composition import (
    compose_text_difference_embedding,
    compose_weighted_embedding,
    compute_score_level_fusion,
    score_positive_negative_concepts,
)
from ml.retrieval.spatial import (
    SpatialRegionCandidate,
    evaluate_box_relationship,
    evaluate_spatial_constraint_on_regions,
    parse_spatial_query,
)


def _basis_unit(dim: int, *active: tuple[int, float]) -> np.ndarray:
    arr = np.zeros((dim,), dtype=np.float32)
    for idx, val in active:
        arr[idx] = float(val)
    return l2_normalize(arr)


def test_compositional_schema_and_weight_validation() -> None:
    """Reject negative, NaN/Inf, missing-signal, and invalid text-diff payloads."""
    with pytest.raises(ValidationError):
        ImageCompositionalSearchRequest(media_id="m1", image_weight=-0.2, target_text="red")

    with pytest.raises(ValidationError):
        ImageCompositionalSearchRequest(media_id="m1", image_weight=float("nan"), target_text="red")

    with pytest.raises(ValidationError):
        ImageCompositionalSearchRequest(
            media_id="m1",
            strategy="text_difference",
            target_text="a black bag",
            source_description=None,
        )

    with pytest.raises(ValidationError):
        ImageCompositionalSearchRequest(
            media_id="m1",
            image_weight=0.0,
            text_weight=0.0,
            target_text=None,
        )

    with pytest.raises(ValidationError):
        ConceptsSearchRequest(negative_concepts=["logo"])  # no positive anchor

    with pytest.raises(ValidationError):
        SpatialCompositionalSearchRequest()

    ok = ImageCompositionalSearchRequest(
        media_id="m1",
        target_text="  a  black   bag ",
        positive_concepts=["a black bag", "a black bag"],
    )
    assert ok.target_text == "a black bag"
    assert ok.positive_concepts == ["a black bag"]


def test_weighted_fusion_boundaries_score_equivalence_and_text_diff() -> None:
    """Verify weighted fusion boundaries, score equivalence, and zero-norm guards."""
    v = _basis_unit(8, (0, 1.0))
    t = _basis_unit(8, (1, 1.0))

    # Pure image boundary reproduces v cleanly
    pure_img = compose_weighted_embedding(v, t, alpha=2.5, beta=0.0, expected_dim=8)
    assert np.allclose(pure_img.vector, v, atol=1e-6)

    # Pure text boundary reproduces t cleanly
    pure_txt = compose_weighted_embedding(v, t, alpha=0.0, beta=3.0, expected_dim=8)
    assert np.allclose(pure_txt.vector, t, atol=1e-6)

    # Combined weighted fusion & exact ranking equivalence with score-level fusion
    fused = compose_weighted_embedding(v, t, alpha=0.35, beta=0.65, expected_dim=8)
    assert abs(float(np.linalg.norm(fused.vector)) - 1.0) < 1e-6

    cands = np.stack(
        [
            _basis_unit(8, (0, 0.2), (1, 0.9)),
            _basis_unit(8, (0, 0.8), (1, 0.4)),
            _basis_unit(8, (0, 0.1), (2, 0.9)),
            _basis_unit(8, (0, -0.5), (1, 0.2)),
        ],
        axis=0,
    )
    emb_scores = np.matmul(cands, fused.vector)
    raw_scores, img_sims, txt_sims, scale_z = compute_score_level_fusion(
        v, t, cands, alpha=0.35, beta=0.65, expected_dim=8
    )
    assert img_sims is not None and txt_sims is not None
    assert abs(scale_z - fused.raw_norm) < 1e-5
    assert np.allclose(raw_scores, emb_scores * scale_z, atol=1e-5)
    assert list(np.argsort(-raw_scores)) == list(np.argsort(-emb_scores))

    # Near-zero cancellation guard & non-finite / unnormalized rejection
    with pytest.raises(ValidationAppError) as err_zero:
        compose_weighted_embedding(v, -v, alpha=0.5, beta=0.5, expected_dim=8)
    assert err_zero.value.error_code == "near_zero_composed_norm"

    bad_nan = v.copy()
    bad_nan[0] = float("nan")
    with pytest.raises(ValidationAppError):
        compose_weighted_embedding(bad_nan, t, alpha=0.5, beta=0.5)

    with pytest.raises(ValidationAppError):
        compose_weighted_embedding(v * 3.0, t, alpha=0.5, beta=0.5)

    # Text-difference arithmetic q = normalize(v + lam * (t_target - t_source))
    t_src = _basis_unit(8, (2, 1.0))
    t_tgt = _basis_unit(8, (3, 1.0))
    diff_res = compose_text_difference_embedding(v, t_src, t_tgt, lam=1.0, expected_dim=8)
    assert abs(float(np.linalg.norm(diff_res.vector)) - 1.0) < 1e-6
    assert diff_res.vector[3] > 0.0 and diff_res.vector[2] < 0.0
    assert diff_res.delta_norm is not None and diff_res.delta_norm > 1.0


def test_concept_scoring_and_spatial_geometry_and_nl_parser() -> None:
    """Verify concept blending, 7 spatial relations, non-self pairing, and deterministic parser."""
    g = _basis_unit(8, (0, 0.7), (1, 0.7))
    r1 = _basis_unit(8, (0, 0.95), (1, 0.1))
    r2 = _basis_unit(8, (4, 1.0))
    pos_vec = _basis_unit(8, (0, 1.0))
    neg_vec = _basis_unit(8, (4, 1.0))

    concept_ev = score_positive_negative_concepts(
        g,
        [r1, r2],
        positive_concepts={"laptop": pos_vec},
        negative_concepts={"logo": neg_vec},
        global_weight=0.4,
        region_weight=0.6,
        negative_weight=0.35,
    )
    assert concept_ev.positive_mean > 0.7
    assert concept_ev.negative_penalty_raw > 0.99
    assert abs(concept_ev.weighted_negative_penalty - 0.35) < 1e-4

    # All 7 2D box geometry predicates
    assert evaluate_box_relationship(
        (0.1, 0.2, 0.3, 0.6), (0.6, 0.2, 0.8, 0.6), "left_of"
    ).satisfied
    assert evaluate_box_relationship(
        (0.6, 0.2, 0.8, 0.6), (0.1, 0.2, 0.3, 0.6), "right_of"
    ).satisfied
    assert evaluate_box_relationship(
        (0.2, 0.05, 0.5, 0.25), (0.2, 0.5, 0.5, 0.8), "above"
    ).satisfied
    assert evaluate_box_relationship(
        (0.2, 0.5, 0.5, 0.8), (0.2, 0.05, 0.5, 0.25), "below"
    ).satisfied
    assert evaluate_box_relationship((0.1, 0.7, 0.4, 0.9), (0.45, 0.7, 0.55, 0.9), "near").satisfied
    assert not evaluate_box_relationship(
        (0.0, 0.0, 0.1, 0.1), (0.8, 0.8, 0.95, 0.95), "near"
    ).satisfied
    assert evaluate_box_relationship(
        (0.2, 0.2, 0.6, 0.6), (0.4, 0.4, 0.8, 0.8), "overlapping"
    ).satisfied
    assert evaluate_box_relationship(
        (0.25, 0.25, 0.45, 0.45), (0.1, 0.1, 0.8, 0.8), "inside"
    ).satisfied

    with pytest.raises(BoundingBoxValidationError):
        evaluate_box_relationship((0.6, 0.2, 0.4, 0.5), (0.1, 0.1, 0.2, 0.2), "left_of")

    # Distinct pair enforcement: single "person" region cannot pair with itself
    reg_only = SpatialRegionCandidate(
        region_id="r_self",
        class_label="person",
        detector_confidence=0.95,
        normalized_bbox_xyxy=(0.1, 0.1, 0.5, 0.9),
        embedding=_basis_unit(8, (0, 1.0)),
    )
    pair_single = evaluate_spatial_constraint_on_regions(
        [reg_only],
        subject_query="person",
        object_query="person",
        relationship="overlapping",
        subject_vector=_basis_unit(8, (0, 1.0)),
        object_vector=_basis_unit(8, (0, 1.0)),
    )
    assert pair_single.satisfied is False

    # Pair with two distinct regions matches cleanly
    reg_kb = SpatialRegionCandidate(
        region_id="r_kb",
        class_label="keyboard",
        detector_confidence=0.92,
        normalized_bbox_xyxy=(0.1, 0.65, 0.65, 0.85),
        embedding=_basis_unit(8, (1, 1.0)),
    )
    reg_ms = SpatialRegionCandidate(
        region_id="r_ms",
        class_label="mouse",
        detector_confidence=0.90,
        normalized_bbox_xyxy=(0.70, 0.68, 0.82, 0.82),
        embedding=_basis_unit(8, (2, 1.0)),
    )
    pair_mk = evaluate_spatial_constraint_on_regions(
        [reg_kb, reg_ms],
        subject_query="a computer mouse",
        object_query="a keyboard",
        relationship="near",
        subject_vector=_basis_unit(8, (2, 1.0)),
        object_vector=_basis_unit(8, (1, 1.0)),
        subject_class_hint="mouse",
        object_class_hint="keyboard",
    )
    assert pair_mk.satisfied is True
    assert pair_mk.subject_region_id == "r_ms"
    assert pair_mk.object_region_id == "r_kb"

    # Deterministic NL relationship parser
    parsed_ok = parse_spatial_query("a computer mouse next to a keyboard")
    assert parsed_ok.parsed is True
    assert parsed_ok.constraints[0].relationship == "near"
    assert parsed_ok.constraints[0].subject_class_hint == "mouse"
    assert parsed_ok.constraints[0].object_class_hint == "keyboard"

    parsed_ambig = parse_spatial_query("a cup left of a laptop above a table")
    assert parsed_ambig.parsed is False
    assert parsed_ambig.constraints == []
    assert parsed_ambig.limitations is not None

    parsed_none = parse_spatial_query("engineers working in a bright studio")
    assert parsed_none.parsed is False
    assert parsed_none.constraints == []
