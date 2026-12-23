"""Pydantic schemas for detectors, detection runs, media regions, and object-level search."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from backend.app.schemas.search import SearchFiltersIn

RegionTypeLiteral = Literal["detected", "manual"]


class DetectorSummaryOut(BaseModel):
    """Safe detector provenance, license, and local artifact readiness metadata."""

    id: str
    registered: bool
    provider: str
    model_identifier: str
    model_revision: str
    architecture: str
    num_classes: int
    relative_artifact_ref: str
    weights_sha256: str
    artifacts_available: bool
    weight_format: str | None = None
    artifact_bytes: int
    preprocessing_fingerprint: str
    requires_nms: bool
    closed_vocabulary: bool
    license: str
    limitations: str | None = None
    created_at: datetime | None = None


class DetectorsListData(BaseModel):
    """Response payload for GET /v1/detectors."""

    items: list[DetectorSummaryOut]
    total: int


class DetectMediaRequest(BaseModel):
    """Optional parameters controlling single-image object detection."""

    detector_id: str | None = None
    model_identifier: str | None = None
    model_revision: str | None = None
    confidence_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    iou_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    max_detections: int | None = Field(default=None, ge=1, le=200)
    force: bool = False
    device_preference: Literal["auto", "cpu", "cuda", "mps"] | None = None
    precision_preference: Literal["auto", "fp32", "fp16"] | None = None


class BatchDetectRequest(BaseModel):
    """Bounded batch object detection across a dataset or media list."""

    dataset_id: str | None = None
    media_ids: list[str] | None = None
    limit: int | None = Field(default=None, ge=1, le=2000)
    detector_id: str | None = None
    confidence_threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    iou_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    max_detections: int | None = Field(default=None, ge=1, le=200)
    force: bool = False


class RegionEmbeddingSummaryOut(BaseModel):
    """Persisted region embedding metadata with optional vector inspection."""

    id: str
    region_id: str
    model_id: str
    model_identifier: str | None = None
    model_revision: str | None = None
    embedding_dimension: int
    dtype: str
    normalized: bool
    relative_embedding_path: str
    source_sha256_hash: str
    embedding_checksum: str
    preprocessing_fingerprint: str
    crop_padding_ratio: float
    processing_status: str
    processing_error: str | None = None
    inference_device: str
    inference_precision: str
    created_at: datetime
    updated_at: datetime
    generated_at: datetime | None = None
    vector: list[float] | None = None


class MediaRegionOut(BaseModel):
    """Canonical bounding-box region within a parent image asset."""

    id: str
    parent_media_asset_id: str
    detection_run_id: str | None = None
    region_type: str
    class_id: int | None = None
    class_label: str
    confidence: float | None = None
    bbox_xyxy: list[float]
    normalized_bbox_xyxy: list[float]
    area_pixels: float
    source_width: int
    source_height: int
    region_fingerprint: str
    created_at: datetime
    embeddings: list[RegionEmbeddingSummaryOut] = Field(default_factory=list)


class DetectMediaData(BaseModel):
    """Response payload for POST /v1/media/{media_id}/detect."""

    run_id: str
    media_asset_id: str
    detector_model_id: str
    detector_identifier: str
    detector_revision: str
    processing_status: str
    detection_count: int
    reused: bool
    duration_ms: float
    regions: list[MediaRegionOut]


class BatchDetectData(BaseModel):
    """Response payload for POST /v1/media/detect/batch."""

    job_id: str
    job_status: str
    detector_model_id: str
    total_items: int
    processed_items: int
    newly_detected: int
    reused_existing: int
    failed_items: int
    total_regions: int
    errors: list[str] = Field(default_factory=list)


class MediaRegionsListData(BaseModel):
    """Response payload for GET /v1/media/{media_id}/regions."""

    media_asset_id: str
    total: int
    items: list[MediaRegionOut]


class EncodeRegionRequest(BaseModel):
    """Optional parameters for generating a CLIP embedding for one MediaRegion."""

    model_id: str | None = None
    model_identifier: str | None = None
    model_revision: str | None = None
    force: bool = False
    device_preference: Literal["auto", "cpu", "cuda", "mps"] | None = None
    precision_preference: Literal["auto", "fp32", "fp16"] | None = None
    include_vector: bool = False


class EncodeRegionData(BaseModel):
    """Response payload for POST /v1/regions/{region_id}/embed."""

    embedding: RegionEmbeddingSummaryOut
    reused: bool
    inference_ms: float


class BatchRegionEmbeddingRequest(BaseModel):
    """Bounded batch encoding request for detected regions."""

    dataset_id: str | None = None
    media_ids: list[str] | None = None
    region_ids: list[str] | None = None
    limit: int | None = Field(default=None, ge=1, le=5000)
    batch_size: int | None = Field(default=None, ge=1, le=32)
    regenerate: bool = False
    model_id: str | None = None


class BatchRegionEmbeddingData(BaseModel):
    """Response payload for POST /v1/regions/embeddings/batch."""

    job_id: str
    job_status: str
    model_id: str
    model_identifier: str
    model_revision: str
    total_items: int
    processed_items: int
    newly_generated: int
    skipped_existing: int
    failed_items: int
    errors: list[str] = Field(default_factory=list)


class ObjectSearchFiltersIn(SearchFiltersIn):
    """Validated object-region and parent-image filters for object retrieval."""

    class_label: str | None = None
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    min_area_pixels: float | None = Field(default=None, gt=0.0)
    region_type: RegionTypeLiteral | None = None

    @field_validator("class_label")
    @classmethod
    def _clean_label(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        return cleaned or None


class ObjectTextSearchRequest(BaseModel):
    """Request payload for natural-language object-level retrieval."""

    query: str = Field(..., min_length=1)
    index_id: str | None = None
    top_k: int | None = Field(default=None, ge=1)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    truncate: bool = False
    group_by_parent_image: bool = False
    allow_stale: bool = False
    filters: ObjectSearchFiltersIn | None = None

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        return cleaned


class ObjectRegionSearchRequest(BaseModel):
    """Request payload for region-to-region similarity search."""

    index_id: str | None = None
    top_k: int | None = Field(default=None, ge=1)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    group_by_parent_image: bool = False
    exclude_query_region: bool = True
    exclude_parent_media: bool = False
    generate_embedding_if_missing: bool = True
    allow_stale: bool = False
    filters: ObjectSearchFiltersIn | None = None


class ObjectSearchHitOut(BaseModel):
    """Ranked object-region search match including bounding box and parent asset link."""

    rank: int
    vector_id: int
    region_id: str
    parent_media_id: str
    embedding_id: str
    region_type: str
    class_id: int | None = None
    class_label: str
    detector_confidence: float | None = None
    bbox_xyxy: list[float]
    normalized_bbox_xyxy: list[float]
    area_pixels: float
    source_width: int
    source_height: int
    similarity_score: float
    mime_type: str
    file_extension: str
    original_filename: str
    content_url: str
    thumbnail_url: str | None = None
    dataset_memberships: list[dict[str, str]] = Field(default_factory=list)


class GroupedParentHitOut(BaseModel):
    """Grouped parent-image search hit retaining all matching regions inside that image."""

    rank: int
    parent_media_id: str
    max_similarity_score: float
    matched_region_count: int
    best_region: ObjectSearchHitOut
    matched_regions: list[ObjectSearchHitOut]
    source_width: int
    source_height: int
    mime_type: str
    file_extension: str
    original_filename: str
    content_url: str
    thumbnail_url: str | None = None
    dataset_memberships: list[dict[str, str]] = Field(default_factory=list)


class ObjectSearchResponseData(BaseModel):
    """Response payload for /v1/search/objects/* endpoints."""

    query_type: str
    model_id: str
    model_identifier: str | None = None
    model_revision: str | None = None
    index_id: str
    index_name: str
    index_domain: str
    index_generation: str | None = None
    index_version: int
    backend_type: str
    similarity_metric: str
    indexed_vector_count: int
    grouping_mode: str
    top_k_target: str
    requested_top_k: int
    returned_count: int
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    exact_filtering: bool = True
    index_stale: bool = False
    truncation_info: dict[str, Any] | None = None
    query_encode_ms: float
    vector_search_ms: float
    metadata_resolve_ms: float
    total_ms: float
    results: list[ObjectSearchHitOut] = Field(default_factory=list)
    grouped_results: list[GroupedParentHitOut] = Field(default_factory=list)
    note: str = (
        "Detector confidence reflects closed-vocabulary localization probability; CLIP cosine "
        "similarity reflects uncalibrated geometric alignment. Neither is a calibrated search "
        "probability."
    )
