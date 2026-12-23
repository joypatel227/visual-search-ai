"""Pydantic schemas for media asset upload, inspection, listing, and deletion."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

MediaType = Literal["image", "video"]
ProcessingStatusType = Literal["pending", "processing", "ready", "failed"]
DatasetSplitType = Literal["train", "validation", "test", "unspecified"]
MediaSortField = Literal["created_at", "original_filename", "file_size_bytes", "width"]
SortOrderType = Literal["asc", "desc"]


class MediaCaptionCreateRequest(BaseModel):
    """Add a verified human or manual caption onto an ingested media asset."""

    caption: str = Field(..., min_length=1, max_length=4000)
    language: str = Field(default="en", min_length=2, max_length=16)
    source: str = Field(default="manual", min_length=1, max_length=64)
    dataset_id: str | None = None


class MediaCaptionOut(BaseModel):
    """Serialized caption linked to a media asset."""

    id: str
    caption: str
    language: str
    source: str
    dataset_asset_id: str | None = None
    created_at: datetime


class MediaAssetProcessingStatusOut(BaseModel):
    """Granular processing, detection, video, lexical, and index sync readiness flags."""

    media_id: str
    media_type: str
    file_processing_status: str
    embedding_ready: bool
    embedding_count: int
    detection_ready: bool
    region_count: int
    video_processed: bool
    video_frame_count: int
    video_segment_count: int
    lexical_indexed: bool
    indexed_domains: list[str] = Field(default_factory=list)
    stale_index_count: int = 0


class MediaAssetOut(BaseModel):
    """Serialized media asset metadata with safe relative paths and API links."""

    id: str
    original_filename: str
    stored_filename: str
    relative_storage_path: str
    thumbnail_path: str | None = None
    media_type: str
    mime_type: str
    file_extension: str
    file_size_bytes: int
    sha256_hash: str
    width: int
    height: int
    duration_ms: int | None = None
    source_type: str
    source_reference: str | None = None
    processing_status: str
    processing_error: str | None = None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None = None
    content_url: str
    thumbnail_url: str | None = None


class MediaAssetDetailOut(MediaAssetOut):
    """Detailed media asset view including attached captions, datasets, & stage statuses."""

    captions: list[MediaCaptionOut] = Field(default_factory=list)
    dataset_ids: list[str] = Field(default_factory=list)
    processing_details: MediaAssetProcessingStatusOut | None = None


class MediaUploadData(BaseModel):
    """Response payload for POST /v1/media/upload."""

    asset: MediaAssetOut
    is_duplicate: bool
    membership_created: bool = False
    captions_added: int = 0


class BatchMediaUploadItemOut(BaseModel):
    """Per-file outcome inside POST /v1/media/upload/batch."""

    filename: str
    status: Literal["created", "duplicate_reused", "failed"]
    asset: MediaAssetOut | None = None
    error: str | None = None


class BatchMediaUploadData(BaseModel):
    """Bounded batch media upload response payload."""

    total_files: int
    created_count: int
    duplicate_count: int
    failed_count: int
    items: list[BatchMediaUploadItemOut]


class PaginatedMediaData(BaseModel):
    """Paginated list of media assets."""

    items: list[MediaAssetOut]
    total: int
    limit: int
    offset: int
    has_more: bool = False


class DeleteMediaData(BaseModel):
    """Response payload for DELETE /v1/media/{media_id}."""

    media_id: str
    deleted_completely: bool
    detached_dataset_id: str | None = None


class MediaProcessRequest(BaseModel):
    """Configure explicit local processing stages for a single media asset."""

    generate_embedding: bool = True
    detect_objects: bool = False
    generate_region_embeddings: bool = False
    sample_video_frames: bool = True
    generate_video_embeddings: bool = True
    sync_indexes: bool = True
    create_missing_indexes: bool = False
    force: bool = False
    run_in_background: bool = False
    model_id: str | None = None


class MediaProcessResponseData(BaseModel):
    """Response from inline or background POST /v1/media/{media_id}/process."""

    media_id: str
    execution_mode: Literal["sync", "async_job"]
    job_id: str
    status: str
    stage_outcomes: dict[str, Any] = Field(default_factory=dict)
