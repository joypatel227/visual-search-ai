"""Pydantic schemas for media asset upload, inspection, listing, and deletion."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

MediaType = Literal["image", "video"]
ProcessingStatusType = Literal["pending", "processing", "ready", "failed"]
DatasetSplitType = Literal["train", "validation", "test", "unspecified"]


class MediaCaptionOut(BaseModel):
    """Serialized caption linked to a media asset."""

    id: str
    caption: str
    language: str
    source: str
    dataset_asset_id: str | None = None
    created_at: datetime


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
    """Detailed media asset view including attached captions and dataset IDs."""

    captions: list[MediaCaptionOut] = Field(default_factory=list)
    dataset_ids: list[str] = Field(default_factory=list)


class MediaUploadData(BaseModel):
    """Response payload for POST /v1/media/upload."""

    asset: MediaAssetOut
    is_duplicate: bool
    membership_created: bool = False
    captions_added: int = 0


class PaginatedMediaData(BaseModel):
    """Paginated list of media assets."""

    items: list[MediaAssetOut]
    total: int
    limit: int
    offset: int


class DeleteMediaData(BaseModel):
    """Response payload for DELETE /v1/media/{media_id}."""

    media_id: str
    deleted_completely: bool
    detached_dataset_id: str | None = None

