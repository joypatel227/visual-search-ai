"""2D canonical bounding-box spatial reasoning and deterministic relationship pattern parsing."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from backend.app.core.exceptions import ValidationAppError
from ml.detection.boxes import BoundingBoxValidationError, compute_iou

SpatialRelationshipType = Literal[
    "left_of",
    "right_of",
    "above",
    "below",
    "near",
    "overlapping",
    "inside",
]

# Maps common user nouns cleanly onto detector COCO class labels without locking out CLIP matching.
COCO_LABEL_ALIASES: dict[str, str] = {
    "person": "person",
    "people": "person",
    "man": "person",
    "woman": "person",
    "human": "person",
    "engineer": "person",
    "developer": "person",
    "guard": "person",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "car": "car",
    "suv": "car",
    "vehicle": "car",
    "motorcycle": "motorbike",
    "motorbike": "motorbike",
    "bus": "bus",
    "truck": "truck",
    "backpack": "backpack",
    "bag": "handbag",
    "cup": "cup",
    "mug": "cup",
    "coffee cup": "cup",
    "coffee mug": "cup",
    "bottle": "bottle",
    "chair": "chair",
    "office chair": "chair",
    "sofa": "sofa",
    "couch": "sofa",
    "pottedplant": "pottedplant",
    "plant": "pottedplant",
    "potted plant": "pottedplant",
    "diningtable": "diningtable",
    "table": "diningtable",
    "desk": "diningtable",
    "tvmonitor": "tvmonitor",
    "monitor": "tvmonitor",
    "screen": "tvmonitor",
    "display": "tvmonitor",
    "computer monitor": "tvmonitor",
    "laptop": "laptop",
    "notebook": "laptop",
    "mouse": "mouse",
    "computer mouse": "mouse",
    "keyboard": "keyboard",
    "computer keyboard": "keyboard",
    "cell phone": "cell phone",
    "cellphone": "cell phone",
    "phone": "cell phone",
    "smartphone": "cell phone",
    "mobile phone": "cell phone",
    "book": "book",
    "notebook book": "book",
}

_ARTICLE_PREFIX_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)

_RELATION_PATTERNS: tuple[tuple[SpatialRelationshipType, re.Pattern[str]], ...] = (
    ("left_of", re.compile(r"\b(?:to\s+the\s+)?left\s+of\b", re.IGNORECASE)),
    ("right_of", re.compile(r"\b(?:to\s+the\s+)?right\s+of\b", re.IGNORECASE)),
    ("above", re.compile(r"\b(?:on\s+top\s+of|above|over)\b", re.IGNORECASE)),
    ("below", re.compile(r"\b(?:underneath|beneath|below|under)\b", re.IGNORECASE)),
    ("near", re.compile(r"\b(?:next\s+to|close\s+to|beside|near)\b", re.IGNORECASE)),
    ("overlapping", re.compile(r"\b(?:overlapping|overlaps)\b", re.IGNORECASE)),
    ("inside", re.compile(r"\b(?:inside|within)\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class SpatialThresholds:
    """Explicit normalized [0, 1] geometric thresholds for 2D bounding-box relations."""

    min_directional_offset: float = 0.01
    near_max_edge_distance: float = 0.25
    near_max_center_distance: float = 0.75
    overlap_min_iou: float = 0.05
    inside_min_containment: float = 0.70


@dataclass(frozen=True)
class SpatialGeometryMetrics:
    """Measured normalized 2D geometry between two candidate boxes."""

    relationship: SpatialRelationshipType
    satisfied: bool
    geometry_score: float
    dx: float
    dy: float
    center_distance: float
    edge_distance: float
    iou: float
    containment_ratio: float


@dataclass(frozen=True)
class SpatialRegionCandidate:
    """Eligible indexed region within a single parent image for pair matching."""

    region_id: str
    class_label: str
    detector_confidence: float | None
    normalized_bbox_xyxy: tuple[float, float, float, float]
    embedding: np.ndarray


@dataclass(frozen=True)
class SpatialPairResult:
    """Result of evaluating one spatial constraint over distinct regions in a parent image."""

    relationship: SpatialRelationshipType
    subject_query: str
    object_query: str
    satisfied: bool
    pair_score: float
    subject_region_id: str | None
    object_region_id: str | None
    subject_class_label: str | None
    object_class_label: str | None
    subject_similarity: float | None
    object_similarity: float | None
    subject_class_matched: bool
    object_class_matched: bool
    geometry: SpatialGeometryMetrics | None


@dataclass(frozen=True)
class ParsedSpatialConstraint:
    """Deterministically extracted subject-relationship-object constraint."""

    subject: str
    relationship: SpatialRelationshipType
    object: str
    subject_class_hint: str | None
    object_class_hint: str | None


@dataclass(frozen=True)
class ParsedSpatialQuery:
    """Deterministic NL spatial pattern parse outcome with explicit ambiguity reporting."""

    original_query: str
    parsed: bool
    constraints: list[ParsedSpatialConstraint] = field(default_factory=list)
    limitations: str | None = None


def resolve_coco_label_hint(phrase: str) -> str | None:
    """Map an explicit phrase onto a COCO class hint if cleanly recognizable."""
    cleaned = _ARTICLE_PREFIX_RE.sub("", phrase.strip().lower()).strip()
    if cleaned in COCO_LABEL_ALIASES:
        return COCO_LABEL_ALIASES[cleaned]
    tokens = cleaned.split()
    for size in (2, 1):
        for idx in range(len(tokens) - size + 1):
            sub = " ".join(tokens[idx : idx + size])
            if sub in COCO_LABEL_ALIASES:
                return COCO_LABEL_ALIASES[sub]
    return None


def parse_spatial_query(query: str) -> ParsedSpatialQuery:
    """Deterministically parse single explicit spatial patterns without LLMs.

    Returns `parsed=False` with an explanation when no pattern matches or multiple/ambiguous
    relationship phrases appear so callers fall back cleanly without inventing constraints.
    """
    cleaned = " ".join(query.strip().split())
    if not cleaned:
        return ParsedSpatialQuery(
            original_query=query,
            parsed=False,
            limitations="Query is empty; no spatial relationship can be extracted.",
        )

    matches: list[tuple[SpatialRelationshipType, re.Match[str]]] = []
    for rel, pattern in _RELATION_PATTERNS:
        for m in pattern.finditer(cleaned):
            matches.append((rel, m))

    if not matches:
        return ParsedSpatialQuery(
            original_query=cleaned,
            parsed=False,
            limitations=(
                "No explicitly supported spatial relationship pattern matched "
                "(supported: left of, right of, above/over, below/under, near/next to/beside, "
                "overlapping, inside/within); falling back to semantic retrieval."
            ),
        )

    if len(matches) > 1:
        return ParsedSpatialQuery(
            original_query=cleaned,
            parsed=False,
            limitations=(
                "Ambiguous natural-language query contains multiple relationship triggers; use "
                "structured spatial constraints instead of relying on automatic parsing."
            ),
        )

    rel, m = matches[0]
    subj_raw = cleaned[: m.start()].strip(" ,.;:")
    obj_raw = cleaned[m.end() :].strip(" ,.;:")
    subj_clean = _ARTICLE_PREFIX_RE.sub("", subj_raw).strip()
    obj_clean = _ARTICLE_PREFIX_RE.sub("", obj_raw).strip()

    if not subj_clean or not obj_clean:
        return ParsedSpatialQuery(
            original_query=cleaned,
            parsed=False,
            limitations=(
                "Spatial trigger requires non-empty subject and object phrases on both sides; "
                "falling back to semantic retrieval."
            ),
        )

    return ParsedSpatialQuery(
        original_query=cleaned,
        parsed=True,
        constraints=[
            ParsedSpatialConstraint(
                subject=subj_clean,
                relationship=rel,
                object=obj_clean,
                subject_class_hint=resolve_coco_label_hint(subj_clean),
                object_class_hint=resolve_coco_label_hint(obj_clean),
            )
        ],
    )


def _validate_normalized_box(box: Sequence[float]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise BoundingBoxValidationError("Normalized box must have 4 coordinates.")
    x1, y1, x2, y2 = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise BoundingBoxValidationError("Normalized box coordinates must be finite.")
    if x1 < -1e-6 or y1 < -1e-6 or x2 > 1.0 + 1e-6 or y2 > 1.0 + 1e-6:
        raise BoundingBoxValidationError("Normalized box coordinates must lie within [0.0, 1.0].")
    if x2 <= x1 or y2 <= y1:
        raise BoundingBoxValidationError("Normalized box must have positive width and height.")
    return (
        max(0.0, x1),
        max(0.0, y1),
        min(1.0, x2),
        min(1.0, y2),
    )


def evaluate_box_relationship(
    subject_box_norm: Sequence[float],
    object_box_norm: Sequence[float],
    relationship: SpatialRelationshipType,
    *,
    thresholds: SpatialThresholds | None = None,
) -> SpatialGeometryMetrics:
    """Evaluate 2D spatial relationship on normalized [0,1] boxes in top-down image coords.

    Note: 2D bounding boxes measure projected image-plane layout only and cannot determine
    3D depth ordering, physical support, or real-world contact.
    """
    thr = thresholds or SpatialThresholds()
    sx1, sy1, sx2, sy2 = _validate_normalized_box(subject_box_norm)
    ox1, oy1, ox2, oy2 = _validate_normalized_box(object_box_norm)

    scx = 0.5 * (sx1 + sx2)
    scy = 0.5 * (sy1 + sy2)
    ocx = 0.5 * (ox1 + ox2)
    ocy = 0.5 * (oy1 + oy2)

    dx = scx - ocx
    dy = scy - ocy
    center_dist = math.hypot(dx, dy)

    gap_x = max(0.0, sx1 - ox2, ox1 - sx2)
    gap_y = max(0.0, sy1 - oy2, oy1 - sy2)
    edge_dist = math.hypot(gap_x, gap_y)

    iou = compute_iou((sx1, sy1, sx2, sy2), (ox1, oy1, ox2, oy2))
    inter_x1 = max(sx1, ox1)
    inter_y1 = max(sy1, oy1)
    inter_x2 = min(sx2, ox2)
    inter_y2 = min(sy2, oy2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    subj_area = (sx2 - sx1) * (sy2 - sy1)
    containment = (inter_area / subj_area) if subj_area > 0.0 else 0.0

    satisfied = False
    geom_score = 0.0
    if relationship == "left_of":
        offset = ocx - scx
        satisfied = offset >= thr.min_directional_offset
        if satisfied:
            horiz = min(1.0, offset / 0.5)
            vert_align = max(0.25, 1.0 - abs(dy))
            geom_score = 0.65 * horiz + 0.35 * vert_align
    elif relationship == "right_of":
        offset = scx - ocx
        satisfied = offset >= thr.min_directional_offset
        if satisfied:
            horiz = min(1.0, offset / 0.5)
            vert_align = max(0.25, 1.0 - abs(dy))
            geom_score = 0.65 * horiz + 0.35 * vert_align
    elif relationship == "above":
        offset = ocy - scy
        satisfied = offset >= thr.min_directional_offset
        if satisfied:
            vert = min(1.0, offset / 0.5)
            horiz_align = max(0.25, 1.0 - abs(dx))
            geom_score = 0.65 * vert + 0.35 * horiz_align
    elif relationship == "below":
        offset = scy - ocy
        satisfied = offset >= thr.min_directional_offset
        if satisfied:
            vert = min(1.0, offset / 0.5)
            horiz_align = max(0.25, 1.0 - abs(dx))
            geom_score = 0.65 * vert + 0.35 * horiz_align
    elif relationship == "near":
        satisfied = (
            edge_dist <= thr.near_max_edge_distance and center_dist <= thr.near_max_center_distance
        )
        if satisfied and thr.near_max_edge_distance > 0.0:
            geom_score = max(0.05, 1.0 - (edge_dist / thr.near_max_edge_distance) * 0.8)
    elif relationship == "overlapping":
        satisfied = iou >= thr.overlap_min_iou
        if satisfied:
            geom_score = min(1.0, iou / 0.5)
    elif relationship == "inside":
        satisfied = containment >= thr.inside_min_containment
        if satisfied:
            geom_score = min(1.0, containment)
    else:
        raise ValidationAppError(f"Unsupported spatial relationship: '{relationship}'.")

    return SpatialGeometryMetrics(
        relationship=relationship,
        satisfied=satisfied,
        geometry_score=round(float(geom_score), 6),
        dx=round(dx, 6),
        dy=round(dy, 6),
        center_distance=round(center_dist, 6),
        edge_distance=round(edge_dist, 6),
        iou=round(float(iou), 6),
        containment_ratio=round(containment, 6),
    )


def evaluate_spatial_constraint_on_regions(
    regions: Sequence[SpatialRegionCandidate],
    *,
    subject_query: str,
    object_query: str,
    relationship: SpatialRelationshipType,
    subject_vector: np.ndarray,
    object_vector: np.ndarray,
    subject_class_filter: str | None = None,
    object_class_filter: str | None = None,
    subject_class_hint: str | None = None,
    object_class_hint: str | None = None,
    require_exact_class_match: bool = False,
    min_role_clip_similarity: float = 0.16,
    class_match_bonus: float = 0.15,
    thresholds: SpatialThresholds | None = None,
) -> SpatialPairResult:
    """Find the strongest valid distinct region pair `(r_s, r_o)` in one parent image.

    Prevents self-matching (`r_s.region_id != r_o.region_id`) and ranks satisfied pairs
    by `0.35 * subj_role_score + 0.35 * obj_role_score + 0.30 * geom.geometry_score`, where
    `role_score = clip_sim + (class_match_bonus if class_matched else 0.0)`.
    """
    eff_subj_cls = (
        subject_class_filter.strip().lower()
        if subject_class_filter
        else (subject_class_hint if require_exact_class_match else None)
    )
    eff_obj_cls = (
        object_class_filter.strip().lower()
        if object_class_filter
        else (object_class_hint if require_exact_class_match else None)
    )

    hint_subj = eff_subj_cls or subject_class_hint
    hint_obj = eff_obj_cls or object_class_hint

    scored_subj: list[tuple[SpatialRegionCandidate, float, bool, float]] = []
    scored_obj: list[tuple[SpatialRegionCandidate, float, bool, float]] = []

    for reg in regions:
        clip_s = float(np.clip(np.dot(subject_vector, reg.embedding), -1.0, 1.0))
        reg_lbl = reg.class_label.strip().lower()
        s_cls_match = bool(hint_subj and reg_lbl == hint_subj)
        if eff_subj_cls is not None:
            if reg_lbl == eff_subj_cls:
                scored_subj.append((reg, clip_s, True, clip_s + class_match_bonus))
        elif s_cls_match or clip_s >= min_role_clip_similarity:
            scored_subj.append(
                (reg, clip_s, s_cls_match, clip_s + (class_match_bonus if s_cls_match else 0.0))
            )

        clip_o = float(np.clip(np.dot(object_vector, reg.embedding), -1.0, 1.0))
        o_cls_match = bool(hint_obj and reg_lbl == hint_obj)
        if eff_obj_cls is not None:
            if reg_lbl == eff_obj_cls:
                scored_obj.append((reg, clip_o, True, clip_o + class_match_bonus))
        elif o_cls_match or clip_o >= min_role_clip_similarity:
            scored_obj.append(
                (reg, clip_o, o_cls_match, clip_o + (class_match_bonus if o_cls_match else 0.0))
            )

    best_tuple: (
        tuple[
            float,
            float,
            SpatialRegionCandidate,
            SpatialRegionCandidate,
            float,
            float,
            bool,
            bool,
            SpatialGeometryMetrics,
        ]
        | None
    ) = None

    for rs, s_clip, s_cls, s_role in scored_subj:
        for ro, o_clip, o_cls, o_role in scored_obj:
            if rs.region_id == ro.region_id:
                continue  # Strict distinct region safeguard (never self-pair)
            geom = evaluate_box_relationship(
                rs.normalized_bbox_xyxy,
                ro.normalized_bbox_xyxy,
                relationship,
                thresholds=thresholds,
            )
            if not geom.satisfied:
                continue
            pair_score = (
                0.35 * max(0.0, s_role) + 0.35 * max(0.0, o_role) + 0.30 * geom.geometry_score
            )
            cand_key = (
                round(pair_score, 6),
                geom.geometry_score,
                rs.region_id,
                ro.region_id,
            )
            if best_tuple is None:
                best_tuple = (
                    pair_score,
                    geom.geometry_score,
                    rs,
                    ro,
                    s_clip,
                    o_clip,
                    s_cls,
                    o_cls,
                    geom,
                )
            else:
                prev_key = (
                    round(best_tuple[0], 6),
                    best_tuple[1],
                    best_tuple[2].region_id,
                    best_tuple[3].region_id,
                )
                if (
                    cand_key[0] > prev_key[0]
                    or (cand_key[0] == prev_key[0] and cand_key[1] > prev_key[1])
                    or (
                        cand_key[0] == prev_key[0]
                        and cand_key[1] == prev_key[1]
                        and (cand_key[2], cand_key[3]) < (prev_key[2], prev_key[3])
                    )
                ):
                    best_tuple = (
                        pair_score,
                        geom.geometry_score,
                        rs,
                        ro,
                        s_clip,
                        o_clip,
                        s_cls,
                        o_cls,
                        geom,
                    )

    if best_tuple is None:
        return SpatialPairResult(
            relationship=relationship,
            subject_query=subject_query,
            object_query=object_query,
            satisfied=False,
            pair_score=0.0,
            subject_region_id=None,
            object_region_id=None,
            subject_class_label=None,
            object_class_label=None,
            subject_similarity=None,
            object_similarity=None,
            subject_class_matched=False,
            object_class_matched=False,
            geometry=None,
        )

    score_val, _g, rs, ro, s_clip, o_clip, s_cls, o_cls, geom = best_tuple
    return SpatialPairResult(
        relationship=relationship,
        subject_query=subject_query,
        object_query=object_query,
        satisfied=True,
        pair_score=round(score_val, 6),
        subject_region_id=rs.region_id,
        object_region_id=ro.region_id,
        subject_class_label=rs.class_label,
        object_class_label=ro.class_label,
        subject_similarity=round(s_clip, 6),
        object_similarity=round(o_clip, 6),
        subject_class_matched=s_cls,
        object_class_matched=o_cls,
        geometry=geom,
    )
