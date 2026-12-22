"""Pydantic schemas for models, multimodal embeddings, similarity, and batch jobs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ModelSummaryOut(BaseModel):
    """Safe model registration and local artifact availability metadata."""

    id: str
    registered: bool
    provider: str
    model_identifier: str
    model_revision: str
    architecture: str
    embedding_dimension: int
    relative_artifact_ref: str
    artifacts_available: bool
    weight_format: str | None = None
    artifact_bytes: int
    preprocessing_fingerprint: str
    tokenizer_fingerprint: str
    license: str | None = None
    limitations: str | None = None
    created_at: datetime | None = None


class ModelsListData(BaseModel):
    """Response payload for GET /v1/models."""

    items: list[ModelSummaryOut]
    total: int


class EncodeImageRequest(BaseModel):
    """Optional overrides for single-image embedding generation."""

    model_id: str | None = None
    model_identifier: str | None = None
    model_revision: str | None = None
    force: bool = False
    device_preference: Literal["auto", "cpu", "cuda", "mps"] | None = None
    precision_preference: Literal["auto", "fp32", "fp16"] | None = None
    include_vector: bool = False


class MediaEmbeddingOut(BaseModel):
    """Persisted media embedding metadata and optional vector inspection."""

    id: str
    media_asset_id: str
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
    processing_error: str | None = None
    inference_device: str
    inference_precision: str
    created_at: datetime
    updated_at: datetime
    generated_at: datetime | None = None
    vector: list[float] | None = None


class EncodeImageData(BaseModel):
    """Response payload for POST /v1/embeddings/images/{media_id}."""

    embedding: MediaEmbeddingOut
    reused: bool
    inference_ms: float


class EncodeTextRequest(BaseModel):
    """Request payload for encoding one or more text queries."""

    text: str | None = None
    texts: list[str] | None = None
    truncate: bool = False
    model_id: str | None = None
    model_identifier: str | None = None
    model_revision: str | None = None
    device_preference: Literal["auto", "cpu", "cuda", "mps"] | None = None
    precision_preference: Literal["auto", "fp32", "fp16"] | None = None
    include_vector: bool = True

    @field_validator("text")
    @classmethod
    def _strip_single(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None


class EncodedTextItemOut(BaseModel):
    """Single encoded text item with explicit token count and truncation metadata."""

    index: int
    embedding_dimension: int
    normalized: bool = True
    raw_norm: float
    original_token_count: int
    used_token_count: int
    max_context_tokens: int
    was_truncated: bool
    inference_ms: float
    device: str
    precision: str
    vector: list[float] | None = None


class EncodeTextData(BaseModel):
    """Response payload for POST /v1/embeddings/text."""

    model_id: str
    model_identifier: str
    model_revision: str
    items: list[EncodedTextItemOut]


class BatchEmbeddingRequest(BaseModel):
    """Request payload for bounded batch embedding generation."""

    dataset_id: str | None = None
    media_ids: list[str] | None = None
    limit: int | None = Field(default=None, ge=1, le=5000)
    batch_size: int | None = Field(default=None, ge=1, le=64)
    regenerate: bool = False
    model_id: str | None = None
    model_identifier: str | None = None
    model_revision: str | None = None
    device_preference: Literal["auto", "cpu", "cuda", "mps"] | None = None
    precision_preference: Literal["auto", "fp32", "fp16"] | None = None


class BatchEmbeddingData(BaseModel):
    """Response payload for POST /v1/embeddings/batch."""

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


class MediaEmbeddingsListData(BaseModel):
    """Response payload for GET /v1/embeddings/media/{media_id}."""

    media_asset_id: str
    items: list[MediaEmbeddingOut]


class SimilarityRequest(BaseModel):
    """Request payload for geometric similarity comparison across text and media."""

    query_text: str | None = None
    query_media_id: str | None = None
    target_texts: list[str] = Field(default_factory=list)
    target_media_ids: list[str] = Field(default_factory=list)
    truncate: bool = False
    model_id: str | None = None
    model_identifier: str | None = None
    model_revision: str | None = None


class SimilarityItemOut(BaseModel):
    """Uncalibrated geometric similarity comparison result."""

    target: str
    cosine_similarity: float
    dot_product: float
    euclidean_distance: float


class SimilarityData(BaseModel):
    """Response payload for POST /v1/embeddings/similarity."""

    model_id: str
    model_identifier: str
    model_revision: str
    comparisons: list[SimilarityItemOut]
    note: str = (
        "Cosine similarity scores reflect geometric alignment, not calibrated probabilities."
    )
