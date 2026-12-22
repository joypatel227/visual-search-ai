"""SQLAlchemy ORM models for the local media and dataset domain (Phase 02)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class MediaAsset(Base):
    """Validated local media file metadata, hash, and processing lifecycle state."""

    __tablename__ = "media_assets"
    __table_args__ = (
        CheckConstraint("file_size_bytes > 0", name="file_size_positive"),
        CheckConstraint("width > 0", name="width_positive"),
        CheckConstraint("height > 0", name="height_positive"),
        CheckConstraint(
            "duration_ms IS NULL OR duration_ms >= 0",
            name="duration_non_negative",
        ),
        CheckConstraint(
            "media_type IN ('image', 'video')",
            name="valid_media_type",
        ),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name="valid_processing_status",
        ),
        Index("ix_media_assets_type_status", "media_type", "processing_status"),
        Index("ix_media_assets_created_at", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    relative_storage_path: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    thumbnail_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    media_type: Mapped[str] = mapped_column(String(32), nullable=False, default="image")
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_extension: Mapped[str] = mapped_column(String(16), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    source_reference: Mapped[str | None] = mapped_column(String(512), nullable=True)
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", index=True
    )
    processing_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    dataset_memberships: Mapped[list[DatasetAsset]] = relationship(
        back_populates="media_asset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    captions: Mapped[list[MediaCaption]] = relationship(
        back_populates="media_asset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    embeddings: Mapped[list[MediaEmbedding]] = relationship(
        back_populates="media_asset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Dataset(Base):
    """Registered local image or caption dataset collection."""

    __tablename__ = "datasets"
    __table_args__ = (
        CheckConstraint(
            "dataset_type IN ('local_folder', 'caption_manifest', 'mixed', 'custom')",
            name="valid_dataset_type",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source: Mapped[str] = mapped_column(String(255), nullable=False, default="local")
    source_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    license_information: Mapped[str | None] = mapped_column(Text, nullable=True)
    dataset_type: Mapped[str] = mapped_column(String(32), nullable=False, default="custom")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    memberships: Mapped[list[DatasetAsset]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DatasetAsset(Base):
    """Association between a registered Dataset and a deduplicated MediaAsset."""

    __tablename__ = "dataset_assets"
    __table_args__ = (
        UniqueConstraint(
            "dataset_id",
            "media_asset_id",
            "split",
            name="uq_dataset_assets_dataset_media_split",
        ),
        CheckConstraint(
            "split IN ('train', 'validation', 'test', 'unspecified')",
            name="valid_split",
        ),
        Index("ix_dataset_assets_dataset_split", "dataset_id", "split"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    dataset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    external_sample_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    split: Mapped[str] = mapped_column(
        String(32), nullable=False, default="unspecified", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    dataset: Mapped[Dataset] = relationship(back_populates="memberships")
    media_asset: Mapped[MediaAsset] = relationship(back_populates="dataset_memberships")
    captions: Mapped[list[MediaCaption]] = relationship(
        back_populates="dataset_asset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class MediaCaption(Base):
    """Textual caption associated with a MediaAsset and optional DatasetAsset."""

    __tablename__ = "media_captions"
    __table_args__ = (CheckConstraint("length(trim(caption)) > 0", name="caption_non_empty"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_asset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("dataset_assets.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    caption: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="manual")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    media_asset: Mapped[MediaAsset] = relationship(back_populates="captions")
    dataset_asset: Mapped[DatasetAsset | None] = relationship(back_populates="captions")


class ProcessingJob(Base):
    """Tracks bounded local ingestion, validation, and verification jobs."""

    __tablename__ = "processing_jobs"
    __table_args__ = (
        CheckConstraint("total_items >= 0", name="total_items_non_negative"),
        CheckConstraint("processed_items >= 0", name="processed_items_non_negative"),
        CheckConstraint("successful_items >= 0", name="successful_items_non_negative"),
        CheckConstraint("failed_items >= 0", name="failed_items_non_negative"),
        CheckConstraint("skipped_items >= 0", name="skipped_items_non_negative"),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'completed_with_errors', 'failed')",
            name="valid_job_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    total_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    successful_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    skipped_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class MLModel(Base):
    """Registered local multimodal model version and configuration provenance."""

    __tablename__ = "ml_models"
    __table_args__ = (
        CheckConstraint("embedding_dimension > 0", name="embedding_dimension_positive"),
        UniqueConstraint(
            "provider",
            "model_identifier",
            "model_revision",
            "preprocessing_fingerprint",
            "tokenizer_fingerprint",
            name="uq_ml_models_identity",
        ),
        Index("ix_ml_models_identifier_revision", "model_identifier", "model_revision"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    provider: Mapped[str] = mapped_column(String(64), nullable=False, default="huggingface")
    model_identifier: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    model_revision: Mapped[str] = mapped_column(String(128), nullable=False)
    architecture: Mapped[str] = mapped_column(String(128), nullable=False)
    embedding_dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    model_artifact_reference: Mapped[str] = mapped_column(String(512), nullable=False)
    model_configuration: Mapped[str] = mapped_column(Text, nullable=False)
    preprocessing_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    tokenizer_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    embeddings: Mapped[list[MediaEmbedding]] = relationship(
        back_populates="model",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class MediaEmbedding(Base):
    """Versioned embedding metadata pointing to a persisted Float32 NumPy .npy vector."""

    __tablename__ = "media_embeddings"
    __table_args__ = (
        CheckConstraint("embedding_dimension > 0", name="embedding_dim_positive"),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name="valid_embedding_status",
        ),
        CheckConstraint(
            "inference_precision IN ('fp32', 'fp16')",
            name="valid_inference_precision",
        ),
        UniqueConstraint(
            "media_asset_id",
            "model_id",
            name="uq_media_embeddings_asset_model",
        ),
        Index("ix_media_embeddings_model_status", "model_id", "processing_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("ml_models.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    embedding_dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    dtype: Mapped[str] = mapped_column(String(16), nullable=False, default="float32")
    normalized: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    relative_embedding_path: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    source_sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    embedding_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    preprocessing_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", index=True
    )
    processing_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    inference_device: Mapped[str] = mapped_column(String(32), nullable=False)
    inference_precision: Mapped[str] = mapped_column(String(16), nullable=False, default="fp32")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )
    generated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    media_asset: Mapped[MediaAsset] = relationship(back_populates="embeddings")
    model: Mapped[MLModel] = relationship(back_populates="embeddings")
