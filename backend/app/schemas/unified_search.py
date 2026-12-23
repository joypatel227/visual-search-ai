"""Discriminated Pydantic v2 schemas for the Phase 11 unified search API."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.schemas.compositional import (
    FusionStrategyLiteral,
    SpatialConstraintIn,
    _validate_clean_phrase_list,
)
from backend.app.schemas.hybrid import HybridFusionLiteral, NormalizationLiteral
from backend.app.schemas.search import DatasetSplitFilterType
from backend.app.schemas.video import VideoScoreAggregationLiteral

SearchModeLiteral = Literal[
    "semantic",
    "lexical",
    "hybrid",
    "object",
    "compositional",
    "spatial",
    "video",
    "auto",
]
SearchTargetLiteral = Literal[
    "image",
    "region",
    "video",
    "video_frame",
    "video_segment",
    "all",
]


class UnifiedSearchFiltersIn(BaseModel):
    """Combined hard metadata, dataset, object, and video temporal filters."""

    dataset_id: str | None = None
    split: DatasetSplitFilterType | None = None
    media_type: Literal["image", "video"] | None = None
    image_format: str | None = None
    source_type: str | None = None
    min_width: int | None = Field(default=None, ge=1)
    max_width: int | None = Field(default=None, ge=1)
    min_height: int | None = Field(default=None, ge=1)
    max_height: int | None = Field(default=None, ge=1)
    class_label: str | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    min_area_pixels: float | None = Field(default=None, ge=0.0)
    video_codec: str | None = None
    container_format: str | None = None
    has_audio: bool | None = None
    min_duration_ms: int | None = Field(default=None, ge=1)
    max_duration_ms: int | None = Field(default=None, ge=1)
    min_timestamp_ms: int | None = Field(default=None, ge=0)
    max_timestamp_ms: int | None = Field(default=None, ge=0)
    created_after: datetime | None = None
    created_before: datetime | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> UnifiedSearchFiltersIn:
        if self.min_width and self.max_width and self.min_width > self.max_width:
            raise ValueError("min_width must not exceed max_width.")
        if self.min_height and self.max_height and self.min_height > self.max_height:
            raise ValueError("min_height must not exceed max_height.")
        if (
            self.min_duration_ms
            and self.max_duration_ms
            and self.min_duration_ms > self.max_duration_ms
        ):
            raise ValueError("min_duration_ms must not exceed max_duration_ms.")
        if (
            self.min_timestamp_ms is not None
            and self.max_timestamp_ms is not None
            and self.min_timestamp_ms > self.max_timestamp_ms
        ):
            raise ValueError("min_timestamp_ms must not exceed max_timestamp_ms.")
        if self.created_after and self.created_before and self.created_after > self.created_before:
            raise ValueError("created_after must not exceed created_before.")
        return self


class UnifiedSearchRequest(BaseModel):
    """Unified search orchestration request schema supporting all Phase 04-09 modes."""

    mode: SearchModeLiteral = "auto"
    target: SearchTargetLiteral = "image"
    query: str | None = Field(default=None, max_length=2000)
    reference_media_id: str | None = None
    reference_region_id: str | None = None
    reference_frame_id: str | None = None
    source_description: str | None = Field(default=None, max_length=500)
    positive_concepts: list[str] = Field(default_factory=list)
    negative_concepts: list[str] = Field(default_factory=list)
    exclude_class_labels: list[str] = Field(default_factory=list)
    spatial_constraints: list[SpatialConstraintIn] = Field(default_factory=list)
    require_spatial_satisfaction: bool = False
    group_by_parent_image: bool = False
    image_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    text_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    negative_weight: float | None = Field(default=None, ge=0.0, le=5.0)
    composition_strategy: FusionStrategyLiteral = "weighted_embedding"
    video_score_aggregation: VideoScoreAggregationLiteral | None = None
    dataset_id: str | None = None
    model_id: str | None = None
    index_id: str | None = None
    region_index_id: str | None = None
    video_frame_index_id: str | None = None
    video_segment_index_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=200)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    profile: str | None = Field(default=None, max_length=64)
    fusion_method: HybridFusionLiteral | None = None
    score_normalization: NormalizationLiteral | None = None
    enable_reranking: bool | None = None
    enable_diversity: bool | None = None
    mmr_lambda: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_no_match_threshold: bool = False
    exclude_reference: bool = True
    truncate: bool = False
    allow_stale: bool = False
    explain: bool = True
    filters: UnifiedSearchFiltersIn | None = None

    @field_validator("query", "source_description")
    @classmethod
    def _clean_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("positive_concepts", "negative_concepts")
    @classmethod
    def _clean_concepts(cls, v: list[str]) -> list[str]:
        return _validate_clean_phrase_list(v, field_name="concepts")

    @field_validator("exclude_class_labels")
    @classmethod
    def _clean_exclusions(cls, v: list[str]) -> list[str]:
        return [
            item.lower()
            for item in _validate_clean_phrase_list(v, field_name="exclude_class_labels")
        ]

    @model_validator(mode="after")
    def _validate_inputs(self) -> UnifiedSearchRequest:
        refs = [
            x
            for x in (
                self.reference_media_id,
                self.reference_region_id,
                self.reference_frame_id,
            )
            if x is not None
        ]
        if len(refs) > 1:
            raise ValueError(
                "Provide at most one visual reference "
                "(reference_media_id, reference_region_id, or reference_frame_id)."
            )
        has_any_signal = bool(
            self.query or refs or self.positive_concepts or self.spatial_constraints
        )
        if not has_any_signal:
            raise ValueError(
                "Provide at least one search signal: query text, reference ID, "
                "positive_concepts, or spatial_constraints."
            )
        for w in (self.image_weight, self.text_weight, self.negative_weight):
            if w is not None and not math.isfinite(w):
                raise ValueError("Weight parameters must be finite.")
        return self


class UnifiedResultBaseOut(BaseModel):
    """Common discriminated fields across all unified search hit representations."""

    result_id: str
    parent_media_id: str
    rank: int
    display_title: str
    media_type: str
    thumbnail_url: str | None = None
    content_url: str
    playback_url: str | None = None
    retrieval_strategy: str
    model_id: str | None = None
    model_identifier: str | None = None
    model_revision: str | None = None
    index_id: str | None = None
    index_name: str | None = None
    index_generation: str | None = None
    ranking_score: float
    score_type: str
    component_scores: dict[str, float | None] = Field(default_factory=dict)
    explanation: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class UnifiedImageResultOut(UnifiedResultBaseOut):
    """Image-level retrieval result."""

    result_type: Literal["image"] = "image"


class UnifiedObjectResultOut(UnifiedResultBaseOut):
    """Object/region-level retrieval result carrying canonical pixel/normalized coordinates."""

    result_type: Literal["region"] = "region"
    region_id: str
    object_class: str
    detection_confidence: float | None = None
    bbox_xyxy: list[float]
    normalized_bbox_xyxy: list[float]
    source_width: int
    source_height: int


class UnifiedVideoResultOut(UnifiedResultBaseOut):
    """Video, keyframe, or temporal-segment result with timestamp playback references."""

    result_type: Literal["video", "video_frame", "video_segment"]
    video_id: str
    frame_id: str | None = None
    segment_id: str | None = None
    start_timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None
    representative_timestamp_ms: int | None = None
    frame_thumbnail_url: str | None = None
    estimated_temporal_boundaries: bool = False


UnifiedSearchResultOut = Annotated[
    UnifiedImageResultOut | UnifiedObjectResultOut | UnifiedVideoResultOut,
    Field(discriminator="result_type"),
]


class UnifiedSearchResponseData(BaseModel):
    """Full response envelope data returned by POST /v1/search and POST /v1/search/upload."""

    requested_mode: str
    resolved_mode: str
    requested_target: str
    resolved_target: str
    applied_strategy: str
    profile_applied: str | None = None
    fallback_reasons: list[str] = Field(default_factory=list)
    query_interpretation: dict[str, Any] = Field(default_factory=dict)
    candidate_counts: dict[str, Any] = Field(default_factory=dict)
    result_count: int
    execution_timing_ms: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    score_semantics: str
    results: list[UnifiedSearchResultOut]


class SearchCapabilitiesData(BaseModel):
    """Machine-readable matrix of supported local search modes, targets, and active indexes."""

    supported_modes: list[str]
    supported_targets: list[str]
    valid_mode_target_matrix: dict[str, list[str]]
    vector_backend_active: str
    faiss_available: bool
    lexical_backend_active: str
    indexed_vectors_by_domain: dict[str, int]
    ready_indexes_by_domain: dict[str, list[dict[str, Any]]]
    default_model_identifier: str
    default_model_revision: str
    active_model_source: str
    limitations: list[str]


class UnifiedProfileItemOut(BaseModel):
    """Validated or experimental retrieval profile metadata exposed to frontend UI."""

    name: str
    description: str
    status: Literal["validated_default", "experimental", "baseline_heuristic"]
    recommended_modes: list[str]
    enabled_channels: list[str]
    fusion_method: str
    channel_weights: dict[str, float]
    enable_rerank: bool
    rerank_weights: dict[str, float]
    enable_diversity: bool
    mmr_lambda: float
    notes: list[str]
    limitations: list[str]


class UnifiedProfilesData(BaseModel):
    """Response container for GET /v1/search/profiles."""

    validated_default_profile: str
    profiles: list[UnifiedProfileItemOut]
