"""Pydantic schemas for video ingestion, processing, frames, segments, and video search."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.schemas.media import MediaAssetOut
from backend.app.schemas.search import DatasetSplitFilterType

SamplingStrategyLiteral = Literal["uniform", "scene_change"]
VideoSearchDomainLiteral = Literal["video_frame", "video_segment", "combined"]
VideoScoreAggregationLiteral = Literal[
    "max_frame", "top_k_mean", "mean_frame", "segment", "combined"
]


class VideoMetadataOut(BaseModel):
    """Technical FFprobe metadata for an ingested local video asset."""

    id: str
    media_asset_id: str
    duration_ms: int
    width: int
    height: int
    video_codec: str
    container_format: str
    average_frame_rate: str
    nominal_frame_rate: str
    time_base: str
    start_time_ms: int
    has_audio: bool
    rotation: int
    is_variable_frame_rate: bool
    created_at: datetime
    updated_at: datetime


class VideoProcessingRunOut(BaseModel):
    """Serialized summary of a video frame sampling and segmentation run."""

    id: str
    media_asset_id: str
    source_checksum: str
    sampling_strategy: str
    sampling_config_fingerprint: str
    sampling_interval_ms: int | None = None
    maximum_frames: int
    scene_threshold: float | None = None
    segment_window_ms: int
    segment_stride_ms: int
    processing_status: str
    total_frames: int
    processed_frames: int
    failed_frames: int
    error_summary: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class VideoMetadataEnvelope(BaseModel):
    """Combined MediaAsset, VideoMetadata, and latest VideoProcessingRun payload."""

    asset: MediaAssetOut
    video_metadata: VideoMetadataOut
    latest_run: VideoProcessingRunOut | None = None


class VideoProcessRequest(BaseModel):
    """Request payload for sampling frames, building segments, and generating embeddings."""

    strategy: SamplingStrategyLiteral | None = None
    interval_ms: int | None = Field(default=None, ge=100, le=300_000)
    max_frames: int | None = Field(default=None, ge=1, le=300)
    start_ms: int = Field(default=0, ge=0)
    end_ms: int | None = Field(default=None, ge=1)
    scene_threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    max_extract_width: int | None = Field(default=None, ge=32, le=3840)
    max_extract_height: int | None = Field(default=None, ge=32, le=2160)
    segment_window_ms: int | None = Field(default=None, ge=500, le=300_000)
    segment_stride_ms: int | None = Field(default=None, ge=250, le=300_000)
    generate_embeddings: bool = True
    generate_segment_embeddings: bool = True
    force_reprocess: bool = False
    model_id: str | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> VideoProcessRequest:
        if self.end_ms is not None and self.end_ms <= self.start_ms:
            raise ValueError("end_ms must exceed start_ms.")
        if (
            self.segment_window_ms is not None
            and self.segment_stride_ms is not None
            and self.segment_stride_ms > self.segment_window_ms
        ):
            raise ValueError("segment_stride_ms must not exceed segment_window_ms.")
        return self


class VideoFrameEmbeddingSummaryOut(BaseModel):
    """Metadata summary for a persisted Float32 CLIP frame embedding."""

    id: str
    video_frame_id: str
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
    processing_status: str
    inference_device: str
    inference_precision: str
    created_at: datetime
    generated_at: datetime | None = None


class VideoFrameOut(BaseModel):
    """Sampled video frame record with timestamp and preview/playback references."""

    id: str
    media_asset_id: str
    processing_run_id: str
    frame_number: int
    timestamp_ms: int
    timestamp_seconds: float
    width: int
    height: int
    thumbnail_relative_path: str | None = None
    thumbnail_url: str | None = None
    playback_url_with_timestamp: str
    frame_fingerprint: str
    embedding_ready: bool = False
    embedding_id: str | None = None
    created_at: datetime


class VideoFrameDetailOut(BaseModel):
    """Detailed VideoFrame inspection payload with parent video metadata and embeddings."""

    frame: VideoFrameOut
    video_asset: MediaAssetOut
    video_metadata: VideoMetadataOut | None = None
    embeddings: list[VideoFrameEmbeddingSummaryOut] = Field(default_factory=list)


class VideoFramesListData(BaseModel):
    """Paginated video frames response payload."""

    media_id: str
    processing_run_id: str | None = None
    items: list[VideoFrameOut]
    total: int
    limit: int
    offset: int


class VideoSegmentEmbeddingSummaryOut(BaseModel):
    """Metadata summary for a pooled VideoSegment embedding."""

    id: str
    video_segment_id: str
    model_id: str
    model_identifier: str | None = None
    model_revision: str | None = None
    embedding_dimension: int
    aggregation_strategy: str
    embedding_checksum: str
    relative_embedding_path: str
    processing_status: str
    created_at: datetime


class VideoSegmentOut(BaseModel):
    """Temporal window segment metadata with member counts and pooled embeddings."""

    id: str
    media_asset_id: str
    processing_run_id: str
    segment_index: int
    start_timestamp_ms: int
    end_timestamp_ms: int
    duration_ms: int
    segment_strategy: str
    frame_count: int
    segment_fingerprint: str
    playback_url_with_range: str
    embedding_ready: bool = False
    embedding_id: str | None = None
    created_at: datetime


class VideoSegmentsListData(BaseModel):
    """Paginated video segments response payload."""

    media_id: str
    processing_run_id: str | None = None
    items: list[VideoSegmentOut]
    total: int
    limit: int
    offset: int


class VideoProcessResponseData(BaseModel):
    """Complete result envelope for POST /v1/media/{media_id}/video/process."""

    run: VideoProcessingRunOut
    reused: bool
    frames_extracted: int
    segments_created: int
    frame_embeddings_generated: int
    frame_embeddings_reused: int
    segment_embeddings_generated: int
    segment_embeddings_reused: int
    elapsed_ms: float


class BatchVideoFrameEmbeddingsRequest(BaseModel):
    """Request payload for bounded batch frame + segment embedding generation."""

    dataset_id: str | None = None
    media_ids: list[str] | None = None
    frame_ids: list[str] | None = None
    limit: int | None = Field(default=None, ge=1, le=5000)
    batch_size: int | None = Field(default=None, ge=1, le=32)
    regenerate: bool = False
    generate_segment_embeddings: bool = True
    model_id: str | None = None


class BatchVideoFrameEmbeddingsData(BaseModel):
    """Job summary for POST /v1/video/frames/embeddings/batch."""

    job_id: str
    status: str
    model_id: str
    total_frames: int
    processed_frames: int
    newly_generated_frames: int
    skipped_existing_frames: int
    failed_frames: int
    segment_embeddings_generated: int
    segment_embeddings_reused: int
    elapsed_ms: float
    errors: list[str] = Field(default_factory=list)


class VideoSearchFiltersIn(BaseModel):
    """Metadata and temporal bounds applied cleanly before nearest-neighbor ranking."""

    dataset_id: str | None = None
    split: DatasetSplitFilterType | None = None
    source_type: str | None = None
    video_codec: str | None = None
    container_format: str | None = None
    has_audio: bool | None = None
    min_duration_ms: int | None = Field(default=None, ge=1)
    max_duration_ms: int | None = Field(default=None, ge=1)
    min_width: int | None = Field(default=None, ge=1)
    max_width: int | None = Field(default=None, ge=1)
    min_height: int | None = Field(default=None, ge=1)
    max_height: int | None = Field(default=None, ge=1)
    min_timestamp_ms: int | None = Field(default=None, ge=0)
    max_timestamp_ms: int | None = Field(default=None, ge=0)
    media_id: str | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None

    @model_validator(mode="after")
    def _validate_ranges(self) -> VideoSearchFiltersIn:
        if (
            self.min_duration_ms is not None
            and self.max_duration_ms is not None
            and self.min_duration_ms > self.max_duration_ms
        ):
            raise ValueError("min_duration_ms must not exceed max_duration_ms.")
        if (
            self.min_width is not None
            and self.max_width is not None
            and self.min_width > self.max_width
        ):
            raise ValueError("min_width must not exceed max_width.")
        if (
            self.min_height is not None
            and self.max_height is not None
            and self.min_height > self.max_height
        ):
            raise ValueError("min_height must not exceed max_height.")
        if (
            self.min_timestamp_ms is not None
            and self.max_timestamp_ms is not None
            and self.min_timestamp_ms > self.max_timestamp_ms
        ):
            raise ValueError("min_timestamp_ms must not exceed max_timestamp_ms.")
        if (
            self.created_after is not None
            and self.created_before is not None
            and self.created_after > self.created_before
        ):
            raise ValueError("created_after must not be later than created_before.")
        return self


class BaseVideoSearchOptions(BaseModel):
    """Shared ranking, index selection, temporal grouping, and filtering controls."""

    frame_index_id: str | None = None
    segment_index_id: str | None = None
    search_domain: VideoSearchDomainLiteral = "video_frame"
    score_aggregation: VideoScoreAggregationLiteral | None = None
    top_k: int | None = Field(default=None, ge=1)
    top_k_frames_agg: int | None = Field(default=None, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    candidate_pool_size: int | None = Field(default=None, ge=10, le=2000)
    max_gap_ms: int | None = Field(default=None, ge=0, le=120_000)
    min_interval_frames: int | None = Field(default=None, ge=1, le=50)
    smoothing_window: int = Field(default=1, ge=1, le=15)
    temporal_nms_iou: float | None = Field(default=None, gt=0.0, le=1.0)
    allow_stale: bool = False
    filters: VideoSearchFiltersIn | None = None


class VideoTextSearchRequest(BaseVideoSearchOptions):
    """Natural-language text-to-video and localized moment search payload."""

    query: str = Field(..., min_length=1)
    truncate: bool = False

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        return cleaned


class VideoImageSearchRequest(BaseVideoSearchOptions):
    """Reference indexed image-to-video search payload."""

    media_id: str = Field(..., min_length=1)
    generate_embedding_if_missing: bool = True


class VideoFrameSearchRequest(BaseVideoSearchOptions):
    """Video-frame-to-video-frame semantic search payload."""

    exclude_query_frame: bool = True
    exclude_same_video: bool = False
    generate_embedding_if_missing: bool = True


class VideoCompositionalSearchRequest(BaseVideoSearchOptions):
    """Image + text weighted compositional search over video frames and segments."""

    reference_media_id: str | None = None
    reference_frame_id: str | None = None
    query_text: str | None = None
    image_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    text_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    truncate: bool = False
    exclude_reference_video: bool = False

    @model_validator(mode="after")
    def _validate_inputs(self) -> VideoCompositionalSearchRequest:
        if self.reference_media_id is not None and self.reference_frame_id is not None:
            raise ValueError("Specify at most one of reference_media_id or reference_frame_id.")
        cleaned = self.query_text.strip() if self.query_text is not None else ""
        has_ref = self.reference_media_id is not None or self.reference_frame_id is not None
        if not has_ref and not cleaned:
            raise ValueError("Provide a reference image/frame or non-empty query_text.")
        for name, val in (("image_weight", self.image_weight), ("text_weight", self.text_weight)):
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{name} must be finite.")
        if self.query_text is not None:
            self.query_text = cleaned or None
        return self


class VideoFrameHitOut(BaseModel):
    """Ranked individual video frame semantic hit."""

    rank: int
    frame_id: str
    media_id: str
    vector_id: int
    frame_number: int
    timestamp_ms: int
    timestamp_seconds: float
    similarity_score: float
    width: int
    height: int
    thumbnail_url: str | None = None
    video_content_url: str
    playback_url_with_timestamp: str


class VideoTemporalIntervalHitOut(BaseModel):
    """Contiguous localized timestamp interval grouped from matching frames."""

    rank: int
    media_id: str
    start_timestamp_ms: int
    end_timestamp_ms: int
    peak_timestamp_ms: int
    frame_count: int
    max_similarity: float
    mean_similarity: float
    smoothed_peak_similarity: float
    matching_frame_ids: list[str]
    matching_timestamps_ms: list[int]
    playback_url_with_range: str


class VideoSegmentHitOut(BaseModel):
    """Ranked mean-pooled temporal video segment hit."""

    rank: int
    segment_id: str
    media_id: str
    vector_id: int
    segment_index: int
    start_timestamp_ms: int
    end_timestamp_ms: int
    frame_count: int
    aggregation_strategy: str
    similarity_score: float
    playback_url_with_range: str


class VideoAggregateHitOut(BaseModel):
    """Video-level ranked match aggregating frame, segment, and localized interval evidence."""

    rank: int
    media_id: str
    original_filename: str
    similarity_score: float
    max_frame_score: float | None = None
    top_k_frame_score: float | None = None
    mean_frame_score: float | None = None
    best_segment_score: float | None = None
    best_timestamp_ms: int | None = None
    best_frame_id: str | None = None
    best_frame_thumbnail_url: str | None = None
    video_thumbnail_url: str | None = None
    playback_url: str
    playback_url_with_timestamp: str
    matching_frame_count: int
    duration_ms: int
    width: int
    height: int
    video_codec: str | None = None
    container_format: str | None = None
    has_audio: bool | None = None
    localized_intervals: list[VideoTemporalIntervalHitOut] = Field(default_factory=list)
    dataset_memberships: list[dict[str, str]] = Field(default_factory=list)


class VideoSearchResponseData(BaseModel):
    """Unified semantic video search response envelope with transparent provenance."""

    query_mode: str
    query_text: str | None = None
    reference_media_id: str | None = None
    reference_frame_id: str | None = None
    applied_image_weight: float | None = None
    applied_text_weight: float | None = None
    search_domain: str
    score_aggregation: str
    model_id: str
    model_identifier: str | None = None
    model_revision: str | None = None
    frame_index_id: str | None = None
    frame_index_name: str | None = None
    frame_backend_type: str | None = None
    segment_index_id: str | None = None
    segment_index_name: str | None = None
    segment_backend_type: str | None = None
    eligible_frame_vectors: int = 0
    eligible_segment_vectors: int = 0
    top_k: int
    token_count: int | None = None
    truncated: bool = False
    encode_ms: float = 0.0
    search_ms: float = 0.0
    grouping_ms: float = 0.0
    total_ms: float = 0.0
    limitations: list[str] = Field(default_factory=list)
    video_hits: list[VideoAggregateHitOut] = Field(default_factory=list)
    frame_hits: list[VideoFrameHitOut] = Field(default_factory=list)
    interval_hits: list[VideoTemporalIntervalHitOut] = Field(default_factory=list)
    segment_hits: list[VideoSegmentHitOut] = Field(default_factory=list)
