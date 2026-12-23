"""Pydantic schemas for Phase 08 hybrid retrieval, sparse FTS5, re-ranking, and compare."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.schemas.compositional import SpatialConstraintIn, _validate_clean_phrase_list
from backend.app.schemas.search import DatasetSplitFilterType

HybridDomainLiteral = Literal["image", "region", "video_frame", "video_segment"]
HybridFusionLiteral = Literal["rrf", "weighted_rrf", "weighted_score"]
NormalizationLiteral = Literal["minmax", "rank", "zscore"]
CompareStrategyLiteral = Literal[
    "dense_only",
    "sparse_only",
    "weighted_score",
    "rrf",
    "weighted_rrf",
    "hybrid_rerank",
    "hybrid_rerank_mmr",
]


class HybridFiltersIn(BaseModel):
    """Hard metadata, dataset, dimension, and video temporal bounds."""

    dataset_id: str | None = None
    split: DatasetSplitFilterType | None = None
    media_type: Literal["image", "video"] | None = None
    image_format: str | None = None
    source_type: str | None = None
    min_width: int | None = Field(default=None, ge=1)
    max_width: int | None = Field(default=None, ge=1)
    min_height: int | None = Field(default=None, ge=1)
    max_height: int | None = Field(default=None, ge=1)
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
    def _validate_bounds(self) -> HybridFiltersIn:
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


class _HybridCommonOptions(BaseModel):
    """Shared profile, candidate budget, fusion, re-ranking, dedup, and MMR controls."""

    domains: list[HybridDomainLiteral] | None = None
    profile: str | None = Field(default=None, max_length=64)
    fusion_method: HybridFusionLiteral | None = None
    rrf_k: int | None = Field(default=None, ge=1, le=1000)
    score_normalization: NormalizationLiteral | None = None
    channel_weights: dict[str, float] | None = None
    dense_candidate_limit: int | None = Field(default=None, ge=1, le=2000)
    sparse_candidate_limit: int | None = Field(default=None, ge=1, le=2000)
    fused_pool_limit: int | None = Field(default=None, ge=1, le=2000)
    rerank_candidate_limit: int | None = Field(default=None, ge=1, le=1000)
    enable_reranking: bool | None = None
    enable_near_duplicate_suppression: bool | None = None
    near_duplicate_threshold: float | None = Field(default=None, ge=0.5, le=1.0)
    enable_diversity: bool | None = None
    mmr_lambda: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_no_match_threshold: bool = False
    min_dense_confidence: float | None = Field(default=None, ge=-1.0, le=1.0)
    exclude_class_labels: list[str] = Field(default_factory=list)
    image_index_id: str | None = None
    region_index_id: str | None = None
    video_frame_index_id: str | None = None
    video_segment_index_id: str | None = None
    top_k: int | None = Field(default=None, ge=1)
    truncate: bool = False
    allow_stale: bool = False
    explain: bool = True
    filters: HybridFiltersIn | None = None

    @field_validator("exclude_class_labels")
    @classmethod
    def _clean_excl(cls, v: list[str]) -> list[str]:
        return [
            item.lower()
            for item in _validate_clean_phrase_list(v, field_name="exclude_class_labels")
        ]

    @field_validator("channel_weights")
    @classmethod
    def _validate_weights(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        if v is None:
            return None
        cleaned: dict[str, float] = {}
        for key, val in v.items():
            fval = float(val)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"channel_weights['{key}'] must be finite and >= 0.")
            cleaned[key] = fval
        return cleaned


class HybridTextSearchRequest(_HybridCommonOptions):
    """Natural-language hybrid dense + sparse lexical retrieval payload."""

    query: str = Field(..., min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def _clean_q(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if not cleaned:
            raise ValueError("query must not be empty.")
        return cleaned


class HybridImageSearchRequest(_HybridCommonOptions):
    """Reference-image hybrid retrieval payload with optional lexical text cue."""

    media_id: str = Field(..., min_length=1)
    query_text: str | None = Field(default=None, max_length=2000)
    exclude_reference_media: bool = True
    generate_embedding_if_missing: bool = True


class HybridCompositionalSearchRequest(_HybridCommonOptions):
    """Hybrid compositional multimodal search combining media, text, and constraints."""

    reference_media_id: str | None = None
    reference_region_id: str | None = None
    reference_frame_id: str | None = None
    query_text: str | None = Field(default=None, max_length=2000)
    image_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    text_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    positive_concepts: list[str] = Field(default_factory=list)
    negative_concepts: list[str] = Field(default_factory=list)
    negative_weight: float | None = Field(default=None, ge=0.0, le=5.0)
    spatial_constraints: list[SpatialConstraintIn] = Field(default_factory=list)
    require_spatial_satisfaction: bool = False
    exclude_reference_media: bool = True

    @field_validator("positive_concepts")
    @classmethod
    def _clean_pos(cls, v: list[str]) -> list[str]:
        return _validate_clean_phrase_list(v, field_name="positive_concepts")

    @field_validator("negative_concepts")
    @classmethod
    def _clean_neg(cls, v: list[str]) -> list[str]:
        return _validate_clean_phrase_list(v, field_name="negative_concepts")

    @model_validator(mode="after")
    def _check_refs(self) -> HybridCompositionalSearchRequest:
        refs = [self.reference_media_id, self.reference_region_id, self.reference_frame_id]
        if sum(1 for r in refs if r is not None) > 1:
            raise ValueError(
                "Specify at most one of reference_media_id, reference_region_id, "
                "or reference_frame_id."
            )
        has_any_text = bool(
            (self.query_text and self.query_text.strip())
            or self.positive_concepts
            or self.spatial_constraints
        )
        if not any(r is not None for r in refs) and not has_any_text:
            raise ValueError("Provide a reference asset or query_text/concepts/spatial constraint.")
        return self


class HybridVideoSearchRequest(_HybridCommonOptions):
    """Hybrid video retrieval fusing video frames, segments, and sparse lexical metadata."""

    query: str | None = Field(default=None, max_length=2000)
    reference_media_id: str | None = None
    reference_frame_id: str | None = None
    image_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    text_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    max_gap_ms: int | None = Field(default=None, ge=0, le=120_000)
    min_interval_frames: int | None = Field(default=None, ge=1, le=50)
    exclude_reference_media: bool = False

    @model_validator(mode="after")
    def _check_video_query(self) -> HybridVideoSearchRequest:
        if self.reference_media_id and self.reference_frame_id:
            raise ValueError("Specify at most one of reference_media_id or reference_frame_id.")
        if not (self.query and self.query.strip()) and not (
            self.reference_media_id or self.reference_frame_id
        ):
            raise ValueError("Provide query text or reference_media_id/reference_frame_id.")
        return self


class HybridCompareRequest(_HybridCommonOptions):
    """Compare multiple fusion/re-ranking/diversity strategies side-by-side on one query."""

    query: str = Field(..., min_length=1, max_length=2000)
    strategies: list[CompareStrategyLiteral] = Field(
        default_factory=lambda: [
            "dense_only",
            "sparse_only",
            "weighted_score",
            "rrf",
            "weighted_rrf",
            "hybrid_rerank",
            "hybrid_rerank_mmr",
        ]
    )


class LexicalRebuildRequest(BaseModel):
    """Payload for POST /v1/search/lexical/rebuild."""

    force_rebuild: bool = False


class LexicalStatusOut(BaseModel):
    """Response payload for GET /v1/search/lexical/status."""

    backend_type: str
    fts5_compiled: bool
    status: str
    tokenizer_name: str
    total_documents: int
    ready_media_count: int
    fts_row_count: int | None = None
    field_weights: dict[str, float]
    index_checksum: str | None = None
    last_rebuilt_at: datetime | None = None
    last_verified_at: datetime | None = None
    error_summary: str | None = None


class LexicalRebuildData(BaseModel):
    """Response payload for POST /v1/search/lexical/rebuild."""

    backend_type: str
    status: str
    total_documents: int
    added_count: int
    updated_count: int
    skipped_unchanged: int
    removed_count: int
    index_checksum: str
    elapsed_ms: float


class LexicalVerifyData(BaseModel):
    """Response payload for POST /v1/search/lexical/verify."""

    integrity_ok: bool
    backend_type: str
    status: str
    total_documents: int
    fts_row_count: int | None = None
    missing_ready_media_count: int
    orphaned_document_count: int
    issues: list[str] = Field(default_factory=list)


class RetrievalProfileOut(BaseModel):
    """Serialized retrieval profile definition."""

    name: str
    description: str
    enabled_channels: list[str]
    channel_budgets: dict[str, int]
    fusion_method: str
    channel_weights: dict[str, float]
    enable_rerank: bool
    rerank_weights: dict[str, float]
    enable_diversity: bool
    mmr_lambda: float
    limitations: list[str] = Field(default_factory=list)


class HybridQueryAnalysisOut(BaseModel):
    """Serialized deterministic query analysis breakdown."""

    raw_query_text: str | None = None
    normalized_query: str | None = None
    detected_intent: str
    recommended_profile: str
    profile_applied: str
    lexical_terms: list[str] = Field(default_factory=list)
    lexical_phrases: list[str] = Field(default_factory=list)
    exact_filename_tokens: list[str] = Field(default_factory=list)
    object_class_hints: list[str] = Field(default_factory=list)
    attribute_terms: list[str] = Field(default_factory=list)
    multi_object_detected: bool = False
    has_video_cues: bool = False
    applicable_channels: list[str] = Field(default_factory=list)
    parsing_limitations: list[str] = Field(default_factory=list)


class HybridHitOut(BaseModel):
    """Ranked multi-domain hybrid search match with explainable trace and evidence."""

    rank: int
    media_id: str
    media_type: str
    original_filename: str
    mime_type: str
    width: int
    height: int
    duration_ms: int | None = None
    final_score: float
    initial_rank: int
    initial_score: float
    rank_delta: int
    mmr_score: float | None = None
    max_similarity_to_selected: float | None = None
    matched_channels: list[str] = Field(default_factory=list)
    channel_ranks: dict[str, int] = Field(default_factory=dict)
    channel_raw_scores: dict[str, float] = Field(default_factory=dict)
    matched_region_ids: list[str] = Field(default_factory=list)
    best_region_id: str | None = None
    best_region_label: str | None = None
    best_frame_id: str | None = None
    best_timestamp_ms: int | None = None
    localized_intervals: list[dict[str, Any]] = Field(default_factory=list)
    collapsed_duplicate_ids: list[str] = Field(default_factory=list)
    content_url: str
    thumbnail_url: str | None = None
    dataset_memberships: list[dict[str, str]] = Field(default_factory=list)
    explanation: dict[str, Any] | None = None


class HybridSearchResponseData(BaseModel):
    """Complete hybrid search response payload with stages, recall pool, and confidence."""

    query_mode: str
    strategy_name: str
    fusion_method: str
    reranking_enabled: bool
    diversity_enabled: bool
    mmr_lambda: float | None = None
    lexical_backend: str
    model_id: str | None = None
    model_identifier: str | None = None
    model_revision: str | None = None
    query_analysis: HybridQueryAnalysisOut
    candidate_pool_stats: dict[str, Any]
    confidence_signals: dict[str, Any]
    applied_constraints: list[str] = Field(default_factory=list)
    stage_latencies_ms: dict[str, float]
    limitations: list[str] = Field(default_factory=list)
    hits: list[HybridHitOut] = Field(default_factory=list)


class HybridCompareStrategyOut(BaseModel):
    """Per-strategy summary returned by POST /v1/search/hybrid/compare."""

    strategy_name: str
    fusion_method: str
    reranking_enabled: bool
    diversity_enabled: bool
    total_ms: float
    candidate_pool_count: int
    top_hits: list[HybridHitOut] = Field(default_factory=list)


class HybridCompareResponseData(BaseModel):
    """Side-by-side comparison response across multiple hybrid configurations."""

    query: str
    top_k: int
    strategies: list[HybridCompareStrategyOut]
