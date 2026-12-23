"""Pydantic schemas for vector indexes, synchronization jobs, and semantic search."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

IndexScopeType = Literal["global", "dataset"]
IndexDomainType = Literal["image", "region", "video_frame", "video_segment"]
DatasetSplitFilterType = Literal["train", "validation", "test", "unspecified"]


class VectorIndexCreateRequest(BaseModel):
    """Request payload for registering a compatible local vector index."""

    index_name: str = Field(..., min_length=1, max_length=255)
    model_id: str | None = None
    index_domain: IndexDomainType = "image"
    scope_type: IndexScopeType = "global"
    dataset_id: str | None = None
    backend_preference: Literal["auto", "faiss", "numpy"] | None = None

    @field_validator("index_name")
    @classmethod
    def _strip_index_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("index_name must not be blank.")
        return cleaned


class VectorIndexOut(BaseModel):
    """Safe vector index metadata and lifecycle status."""

    id: str
    model_id: str
    model_identifier: str | None = None
    model_revision: str | None = None
    index_name: str
    index_domain: str = "image"
    scope_type: str
    dataset_id: str | None = None
    backend_type: str
    index_type: str
    similarity_metric: str
    embedding_dimension: int
    index_version: int
    active_generation: str | None = None
    vector_count: int
    relative_index_path: str | None = None
    index_checksum: str | None = None
    manifest_checksum: str | None = None
    status: str
    created_at: datetime
    updated_at: datetime
    last_built_at: datetime | None = None
    last_verified_at: datetime | None = None
    error_summary: str | None = None


class VectorIndexListData(BaseModel):
    """Response payload for GET /v1/indexes."""

    items: list[VectorIndexOut]
    total: int


class VectorIndexBuildRequest(BaseModel):
    """Optional parameters for build or rebuild operations."""

    limit: int | None = Field(default=None, ge=1, le=100000)


class VectorIndexOperationData(BaseModel):
    """Response payload for index build, sync, rebuild, and verify endpoints."""

    index: VectorIndexOut
    job_id: str | None = None
    job_status: str | None = None
    added_count: int = 0
    updated_count: int = 0
    removed_count: int = 0
    skipped_invalid_count: int = 0
    errors: list[str] = Field(default_factory=list)
    estimated_memory_bytes: int = 0
    artifact_size_bytes: int = 0
    integrity_ok: bool = True


class DeleteIndexData(BaseModel):
    """Response payload for DELETE /v1/indexes/{index_id}."""

    deleted_index_id: str


class SearchFiltersIn(BaseModel):
    """Validated metadata filters applied before/during exact search."""

    dataset_id: str | None = None
    split: DatasetSplitFilterType | None = None
    media_type: str | None = None
    image_format: str | None = None
    source_type: str | None = None
    min_width: int | None = Field(default=None, ge=1)
    max_width: int | None = Field(default=None, ge=1)
    min_height: int | None = Field(default=None, ge=1)
    max_height: int | None = Field(default=None, ge=1)
    created_after: datetime | None = None
    created_before: datetime | None = None

    @model_validator(mode="after")
    def _validate_ranges(self) -> SearchFiltersIn:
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
            self.created_after is not None
            and self.created_before is not None
            and self.created_after > self.created_before
        ):
            raise ValueError("created_after must not be later than created_before.")
        return self


class TextSearchRequest(BaseModel):
    """Request payload for natural-language text-to-image semantic search."""

    query: str = Field(..., min_length=1)
    index_id: str | None = None
    top_k: int | None = Field(default=None, ge=1)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    truncate: bool = False
    allow_stale: bool = False
    filters: SearchFiltersIn | None = None

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        return cleaned


class ImageSearchRequest(BaseModel):
    """Request payload for existing media asset image-to-image semantic search."""

    index_id: str | None = None
    top_k: int | None = Field(default=None, ge=1)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    exclude_query_media: bool = True
    generate_embedding_if_missing: bool = True
    allow_stale: bool = False
    filters: SearchFiltersIn | None = None


class SearchHitOut(BaseModel):
    """Single ranked semantic search match with safe relative media URLs."""

    rank: int
    vector_id: int
    media_id: str
    embedding_id: str
    similarity_score: float
    width: int
    height: int
    mime_type: str
    file_extension: str
    original_filename: str
    source_type: str
    content_url: str
    thumbnail_url: str | None = None
    dataset_memberships: list[dict[str, str]] = Field(default_factory=list)


class SearchResponseData(BaseModel):
    """Structured response payload for semantic visual search queries."""

    query_type: str
    model_id: str
    model_identifier: str | None = None
    model_revision: str | None = None
    index_id: str
    index_name: str
    index_generation: str | None = None
    index_version: int
    backend_type: str
    similarity_metric: str
    indexed_vector_count: int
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
    results: list[SearchHitOut]
    note: str = (
        "Cosine similarity scores reflect geometric alignment in unit-norm embedding space, "
        "not calibrated probabilities."
    )
