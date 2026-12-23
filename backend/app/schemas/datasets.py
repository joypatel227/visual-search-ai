"""Pydantic schemas for datasets, ingestion jobs, and computed dataset statistics."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from backend.app.schemas.media import DatasetSplitType, MediaAssetOut, MediaCaptionOut

DatasetType = Literal["local_folder", "caption_manifest", "mixed", "custom"]
IngestModeType = Literal["folder", "manifest"]


class DatasetCreateRequest(BaseModel):
    """Request payload for registering a local dataset."""

    name: str = Field(min_length=1, max_length=255)
    description: str = Field(default="", max_length=4000)
    source: str = Field(default="local", min_length=1, max_length=255)
    source_version: str | None = Field(default=None, max_length=64)
    license_information: str | None = Field(default=None, max_length=4000)
    dataset_type: DatasetType = "custom"

    @field_validator("name", "source")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty.")
        return cleaned


class DatasetOut(BaseModel):
    """Serialized dataset metadata."""

    id: str
    name: str
    description: str
    source: str
    source_version: str | None = None
    license_information: str | None = None
    dataset_type: str
    asset_count: int = 0
    created_at: datetime
    updated_at: datetime


class PaginatedDatasetsData(BaseModel):
    """Paginated list of registered datasets."""

    items: list[DatasetOut]
    total: int
    limit: int
    offset: int


class DimensionDistributionOut(BaseModel):
    """Computed width, height, and resolution bucket statistics."""

    min_width: int | None = None
    max_width: int | None = None
    avg_width: float | None = None
    min_height: int | None = None
    max_height: int | None = None
    avg_height: float | None = None
    buckets: dict[str, int]


class CrossSplitDuplicateOut(BaseModel):
    """Identical image hash occurring across multiple dataset splits."""

    media_asset_id: str
    sha256_hash: str
    splits: list[str]
    dataset_ids: list[str]


class DatasetStatisticsOut(BaseModel):
    """Actual computed dataset or global media statistics."""

    total_media_assets: int
    total_dataset_memberships: int
    unique_images: int
    duplicate_files_reused: int
    processing_status_counts: dict[str, int]
    format_distribution: dict[str, int]
    dimension_distribution: DimensionDistributionOut
    total_storage_bytes: int
    caption_count: int
    split_counts: dict[str, int]
    cross_split_duplicate_count: int
    cross_split_duplicates: list[CrossSplitDuplicateOut]


class DatasetDetailData(BaseModel):
    """Dataset metadata paired with computed statistics."""

    dataset: DatasetOut
    statistics: DatasetStatisticsOut


class DatasetIngestRequest(BaseModel):
    """Request payload for bounded local folder or manifest ingestion inside datasets/."""

    mode: IngestModeType
    relative_path: str = Field(min_length=1, max_length=512)
    split: DatasetSplitType = "unspecified"
    max_samples: int | None = Field(default=None, ge=1, le=10000)
    recursive: bool = True

    @field_validator("relative_path")
    @classmethod
    def _validate_relative_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or "\x00" in cleaned:
            raise ValueError("relative_path must be a valid non-empty relative path.")
        if cleaned.startswith(("/", "\\")) or (len(cleaned) >= 2 and cleaned[1] == ":"):
            raise ValueError("relative_path must stay relative to the datasets directory.")
        return cleaned


class ProcessingJobOut(BaseModel):
    """Serialized background or bounded ingestion/verification job status."""

    id: str
    job_type: str
    status: str
    media_asset_id: str | None = None
    dataset_id: str | None = None
    parent_job_id: str | None = None
    current_stage: str | None = None
    progress_percent: float = 0.0
    total_items: int
    processed_items: int
    successful_items: int
    failed_items: int
    skipped_items: int
    error_summary: list[str] = Field(default_factory=list)
    result_summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    cancel_requested_at: datetime | None = None
    interrupted_at: datetime | None = None
    updated_at: datetime | None = None


class DatasetIngestData(BaseModel):
    """Response payload for POST /v1/datasets/{dataset_id}/ingest."""

    dataset_id: str
    job: ProcessingJobOut
    new_assets_created: int
    duplicate_assets_reused: int
    memberships_created: int
    captions_added: int
    errors: list[str] = Field(default_factory=list)


class DatasetAssetItemOut(BaseModel):
    """Dataset membership entry combining split, media metadata, and captions."""

    dataset_asset_id: str
    split: str
    external_sample_id: str | None = None
    created_at: datetime
    media: MediaAssetOut
    captions: list[MediaCaptionOut] = Field(default_factory=list)


class PaginatedDatasetAssetsData(BaseModel):
    """Paginated assets belonging to a dataset."""

    dataset_id: str
    items: list[DatasetAssetItemOut]
    total: int
    limit: int
    offset: int


class DatasetUpdateRequest(BaseModel):
    """Request payload for updating dataset metadata without touching shared media."""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=4000)
    source: str | None = Field(default=None, min_length=1, max_length=255)
    source_version: str | None = Field(default=None, max_length=64)
    license_information: str | None = Field(default=None, max_length=4000)
    dataset_type: DatasetType | None = None


class DeleteDatasetData(BaseModel):
    """Response payload for DELETE /v1/datasets/{dataset_id}."""

    dataset_id: str
    deleted: bool
    detached_memberships_count: int
    preserved_media_count: int


class DatasetMediaAttachRequest(BaseModel):
    """Attach an existing MediaAsset into a dataset split with optional caption."""

    split: DatasetSplitType = "unspecified"
    external_sample_id: str | None = Field(default=None, max_length=255)
    caption: str | None = Field(default=None, max_length=2000)
    language: str = Field(default="en", min_length=2, max_length=16)


class DatasetProcessRequest(BaseModel):
    """Configure unified multi-stage processing across all ready assets in a dataset."""

    generate_embeddings: bool = True
    detect_objects: bool = False
    generate_region_embeddings: bool = False
    process_videos: bool = True
    sync_indexes: bool = True
    force: bool = False
    run_in_background: bool = True
    max_assets: int | None = Field(default=None, ge=1, le=5000)


class PaginatedJobsData(BaseModel):
    """Paginated job listing envelope."""

    items: list[ProcessingJobOut]
    total: int
    limit: int
    offset: int
    worker_max_concurrency: int = 1
    active_job_count: int = 0
