"""Pydantic request and response schemas for Phase 06 compositional & spatial retrieval."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.schemas.detection import ObjectSearchFiltersIn

RetrievalDomainLiteral = Literal["image", "region", "context"]
FusionStrategyLiteral = Literal["weighted_embedding", "score_fusion", "text_difference"]
SpatialRelationLiteral = Literal[
    "left_of",
    "right_of",
    "above",
    "below",
    "near",
    "overlapping",
    "inside",
]


def _validate_clean_phrase_list(values: list[str], *, field_name: str) -> list[str]:
    cleaned: list[str] = []
    for raw in values:
        item = " ".join(str(raw).strip().split())
        if not item:
            raise ValueError(f"{field_name} entries must not be blank.")
        if item not in cleaned:
            cleaned.append(item)
    return cleaned


def _validate_optional_finite_non_neg(value: float | None, *, name: str) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0.")
    return float(value)


class SpatialConstraintIn(BaseModel):
    """Structured canonical 2D spatial relationship constraint between subject and object."""

    subject: str = Field(..., min_length=1, max_length=200)
    relationship: SpatialRelationLiteral
    object: str = Field(..., min_length=1, max_length=200)
    subject_class_label: str | None = Field(default=None, max_length=128)
    object_class_label: str | None = Field(default=None, max_length=128)
    require_exact_class_match: bool = False
    min_role_similarity: float = Field(default=0.16, ge=-1.0, le=1.0)

    @field_validator("subject", "object")
    @classmethod
    def _clean_role(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Spatial subject/object phrase must not be blank.")
        return cleaned

    @field_validator("subject_class_label", "object_class_label")
    @classmethod
    def _clean_cls(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        return cleaned or None


class _CompositionalCommonMixin(BaseModel):
    """Shared bounded weight, concept, spatial, and filtering options."""

    positive_concepts: list[str] = Field(default_factory=list)
    negative_concepts: list[str] = Field(default_factory=list)
    negative_weight: float | None = Field(default=None, ge=0.0, le=5.0)
    exclude_class_labels: list[str] = Field(default_factory=list)
    spatial_constraints: list[SpatialConstraintIn] = Field(default_factory=list)
    global_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    region_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    spatial_bonus_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    require_spatial_satisfaction: bool = False
    image_index_id: str | None = None
    region_index_id: str | None = None
    top_k: int | None = Field(default=None, ge=1)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    truncate: bool = False
    allow_stale: bool = False
    candidate_pool_size: int | None = Field(default=None, ge=1, le=2000)
    exact_candidate_scan: bool = False
    filters: ObjectSearchFiltersIn | None = None

    @field_validator("positive_concepts")
    @classmethod
    def _clean_pos_concepts(cls, v: list[str]) -> list[str]:
        return _validate_clean_phrase_list(v, field_name="positive_concepts")

    @field_validator("negative_concepts")
    @classmethod
    def _clean_neg_concepts(cls, v: list[str]) -> list[str]:
        return _validate_clean_phrase_list(v, field_name="negative_concepts")

    @field_validator("exclude_class_labels")
    @classmethod
    def _clean_excl_classes(cls, v: list[str]) -> list[str]:
        return [
            item.lower()
            for item in _validate_clean_phrase_list(v, field_name="exclude_class_labels")
        ]


class ImageCompositionalSearchRequest(_CompositionalCommonMixin):
    """Compositional search anchored by an indexed MediaAsset plus text/concepts/constraints."""

    media_id: str = Field(..., min_length=1)
    target_text: str | None = None
    source_description: str | None = None
    strategy: FusionStrategyLiteral = "weighted_embedding"
    retrieval_domain: RetrievalDomainLiteral = "image"
    image_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    text_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    text_diff_lambda: float | None = Field(default=None, ge=0.0, le=10.0)
    exclude_reference_media: bool = True
    generate_embedding_if_missing: bool = True

    @field_validator("media_id")
    @classmethod
    def _strip_media_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("media_id must not be blank.")
        return cleaned

    @field_validator("target_text", "source_description")
    @classmethod
    def _strip_opt_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        return cleaned or None

    @model_validator(mode="after")
    def _validate_strategy_and_weights(self) -> ImageCompositionalSearchRequest:
        _validate_optional_finite_non_neg(self.image_weight, name="image_weight")
        _validate_optional_finite_non_neg(self.text_weight, name="text_weight")
        _validate_optional_finite_non_neg(self.text_diff_lambda, name="text_diff_lambda")
        if self.strategy == "text_difference" and (
            not self.source_description or not self.target_text
        ):
            raise ValueError(
                "text_difference strategy requires both source_description and target_text."
            )
        if (
            self.image_weight == 0.0
            and (self.text_weight == 0.0 or not self.target_text)
            and not self.positive_concepts
            and not self.spatial_constraints
        ):
            raise ValueError(
                "Zero image_weight without active target_text, positive_concepts, or "
                "spatial_constraints leaves no semantic query signal."
            )
        return self


class RegionCompositionalSearchRequest(_CompositionalCommonMixin):
    """Compositional search anchored by an existing MediaRegion plus text modification."""

    region_id: str = Field(..., min_length=1)
    target_text: str | None = None
    source_description: str | None = None
    strategy: FusionStrategyLiteral = "weighted_embedding"
    retrieval_domain: RetrievalDomainLiteral = "region"
    image_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    text_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    text_diff_lambda: float | None = Field(default=None, ge=0.0, le=10.0)
    exclude_query_region: bool = True
    exclude_parent_media: bool = False
    generate_embedding_if_missing: bool = True

    @field_validator("region_id")
    @classmethod
    def _strip_region_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("region_id must not be blank.")
        return cleaned

    @field_validator("target_text", "source_description")
    @classmethod
    def _strip_opt_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        return cleaned or None

    @model_validator(mode="after")
    def _validate_strategy_and_weights(self) -> RegionCompositionalSearchRequest:
        _validate_optional_finite_non_neg(self.image_weight, name="image_weight")
        _validate_optional_finite_non_neg(self.text_weight, name="text_weight")
        _validate_optional_finite_non_neg(self.text_diff_lambda, name="text_diff_lambda")
        if self.strategy == "text_difference" and (
            not self.source_description or not self.target_text
        ):
            raise ValueError(
                "text_difference strategy requires both source_description and target_text."
            )
        if (
            self.image_weight == 0.0
            and (self.text_weight == 0.0 or not self.target_text)
            and not self.positive_concepts
            and not self.spatial_constraints
        ):
            raise ValueError(
                "Zero image_weight without active target_text, positive_concepts, or "
                "spatial_constraints leaves no semantic query signal."
            )
        return self


class ConceptsSearchRequest(_CompositionalCommonMixin):
    """Multi-concept positive/negative and context-aware global+region retrieval."""

    query: str | None = None
    retrieval_domain: RetrievalDomainLiteral = "context"

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        return cleaned or None

    @model_validator(mode="after")
    def _validate_has_signal(self) -> ConceptsSearchRequest:
        if not self.query and not self.positive_concepts and not self.spatial_constraints:
            raise ValueError(
                "Provide at least one positive anchor (query, positive_concepts, or "
                "spatial_constraints)."
            )
        return self


class SpatialCompositionalSearchRequest(_CompositionalCommonMixin):
    """Structured or parsed deterministic 2D spatial relationship retrieval."""

    query: str | None = None
    constraints: list[SpatialConstraintIn] = Field(default_factory=list)
    auto_parse_query: bool = True
    retrieval_domain: RetrievalDomainLiteral = "context"

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        return cleaned or None

    @model_validator(mode="after")
    def _validate_has_constraints_or_query(self) -> SpatialCompositionalSearchRequest:
        if not self.query and not self.constraints and not self.spatial_constraints:
            raise ValueError(
                "Provide either structured constraints or a natural-language spatial query."
            )
        return self


class MatchedRegionEvidenceOut(BaseModel):
    """Matching region evidence contributing to a compositional or context hit."""

    region_id: str
    class_label: str
    detector_confidence: float | None = None
    bbox_xyxy: list[float]
    normalized_bbox_xyxy: list[float]
    similarity_score: float


class SpatialEvidenceOut(BaseModel):
    """Explicit 2D bounding-box geometry evidence for a single spatial constraint."""

    relationship: str
    subject_query: str
    object_query: str
    satisfied: bool
    pair_score: float
    subject_region_id: str | None = None
    object_region_id: str | None = None
    subject_class_label: str | None = None
    object_class_label: str | None = None
    subject_similarity: float | None = None
    object_similarity: float | None = None
    subject_class_matched: bool = False
    object_class_matched: bool = False
    edge_distance: float | None = None
    center_distance: float | None = None
    iou: float | None = None
    containment_ratio: float | None = None
    geometry_score: float | None = None


class ConceptBreakdownOut(BaseModel):
    """Positive support and soft negative penalty details separated from class exclusion."""

    positive_scores: dict[str, float] = Field(default_factory=dict)
    negative_scores: dict[str, float] = Field(default_factory=dict)
    positive_mean: float = 0.0
    negative_penalty_raw: float = 0.0
    weighted_negative_penalty: float = 0.0


class ScoreBreakdownOut(BaseModel):
    """Transparent component scores backing each compositional ranking position."""

    image_similarity: float | None = None
    text_similarity: float | None = None
    global_similarity: float | None = None
    region_similarity: float | None = None
    positive_concept_score: float = 0.0
    negative_concept_penalty: float = 0.0
    spatial_bonus: float = 0.0
    final_score: float


class CompositionalHitOut(BaseModel):
    """Ranked compositional result linking parent media, regions, spatial proof, and scores."""

    rank: int
    parent_media_id: str
    region_id: str | None = None
    vector_id: int | None = None
    scores: ScoreBreakdownOut
    concepts: ConceptBreakdownOut | None = None
    spatial_evidence: list[SpatialEvidenceOut] = Field(default_factory=list)
    all_spatial_satisfied: bool = True
    matched_regions: list[MatchedRegionEvidenceOut] = Field(default_factory=list)
    width: int
    height: int
    mime_type: str
    file_extension: str
    original_filename: str
    content_url: str
    thumbnail_url: str | None = None
    dataset_memberships: list[dict[str, str]] = Field(default_factory=list)


class CompositionalQueryInterpretationOut(BaseModel):
    """Exact interpretation of weights, parsed constraints, and fallback notes."""

    reference_type: str
    reference_id: str | None = None
    target_text: str | None = None
    source_description: str | None = None
    parsed_spatial_query: bool = False
    spatial_constraints_count: int = 0
    positive_concepts_count: int = 0
    negative_concepts_count: int = 0
    excluded_class_labels: list[str] = Field(default_factory=list)
    formula: str | None = None
    raw_composed_norm: float | None = None
    score_fusion_scaling_factor: float | None = None
    delta_norm: float | None = None
    parse_limitations: str | None = None


class CompositionalSearchResponseData(BaseModel):
    """Structured response payload for /v1/search/compositional/* endpoints."""

    search_strategy: str
    model_id: str
    model_identifier: str | None = None
    model_revision: str | None = None
    retrieval_domain: str
    image_index_id: str | None = None
    region_index_id: str | None = None
    applied_weights: dict[str, float] = Field(default_factory=dict)
    query_interpretation: CompositionalQueryInterpretationOut
    requested_top_k: int
    returned_count: int
    candidate_pool_evaluated: int
    exact_candidate_scan: bool
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    exact_filtering: bool = True
    index_stale: bool = False
    truncation_info: dict[str, Any] | None = None
    reference_lookup_ms: float = 0.0
    text_encode_ms: float = 0.0
    image_encode_ms: float = 0.0
    composition_ms: float = 0.0
    global_search_ms: float = 0.0
    region_search_ms: float = 0.0
    spatial_eval_ms: float = 0.0
    metadata_resolve_ms: float = 0.0
    total_ms: float = 0.0
    results: list[CompositionalHitOut] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    note: str = (
        "Zero-shot compositional and composite scores reflect heuristic dual-encoder geometric "
        "alignment, not learned syntactic reasoning or calibrated relevance probabilities."
    )
