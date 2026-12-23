"""SQLAlchemy ORM models (Phases 02-10): media, models, regions, videos, lexical, & training."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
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
    detection_runs: Mapped[list[DetectionRun]] = relationship(
        back_populates="media_asset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    regions: Mapped[list[MediaRegion]] = relationship(
        back_populates="parent_media_asset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    video_metadata: Mapped[VideoMetadata | None] = relationship(
        back_populates="media_asset",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    video_processing_runs: Mapped[list[VideoProcessingRun]] = relationship(
        back_populates="media_asset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    lexical_document: Mapped[LexicalDocument | None] = relationship(
        back_populates="media_asset",
        uselist=False,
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
    """Tracks local ingestion, media processing, indexing, and background worker jobs."""

    __tablename__ = "processing_jobs"
    __table_args__ = (
        CheckConstraint("total_items >= 0", name="total_items_non_negative"),
        CheckConstraint("processed_items >= 0", name="processed_items_non_negative"),
        CheckConstraint("successful_items >= 0", name="successful_items_non_negative"),
        CheckConstraint("failed_items >= 0", name="failed_items_non_negative"),
        CheckConstraint("skipped_items >= 0", name="skipped_items_non_negative"),
        CheckConstraint(
            "progress_percent >= 0.0 AND progress_percent <= 100.0",
            name="progress_percent_bounds",
        ),
        CheckConstraint(
            "status IN ("
            "'pending', 'queued', 'running', 'cancel_requested', "
            "'cancelled', 'interrupted', 'completed', 'completed_with_errors', 'failed')",
            name="valid_job_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    media_asset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    dataset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    parent_job_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("processing_jobs.id", ondelete="SET NULL"),
        nullable=True,
    )
    current_stage: Mapped[str | None] = mapped_column(String(128), nullable=True)
    progress_percent: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    request_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    result_summary_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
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
    cancel_requested_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    interrupted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=_utc_now, onupdate=_utc_now
    )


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
    index_entries: Mapped[list[VectorIndexEntry]] = relationship(
        back_populates="media_embedding",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DetectorModel(Base):
    """Registered local object-detector artifact, weights checksum, and configuration provenance."""

    __tablename__ = "detector_models"
    __table_args__ = (
        CheckConstraint("num_classes > 0", name="detector_num_classes_positive"),
        UniqueConstraint(
            "provider",
            "model_identifier",
            "model_revision",
            "preprocessing_fingerprint",
            "weights_sha256",
            name="uq_detector_models_identity",
        ),
        Index("ix_detector_models_identifier_revision", "model_identifier", "model_revision"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    provider: Mapped[str] = mapped_column(String(64), nullable=False, default="huggingface")
    model_identifier: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    model_revision: Mapped[str] = mapped_column(String(128), nullable=False)
    architecture: Mapped[str] = mapped_column(String(128), nullable=False)
    num_classes: Mapped[int] = mapped_column(Integer, nullable=False)
    model_artifact_reference: Mapped[str] = mapped_column(String(512), nullable=False)
    weights_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    model_configuration: Mapped[str] = mapped_column(Text, nullable=False)
    preprocessing_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    license_name: Mapped[str] = mapped_column(String(64), nullable=False, default="Apache-2.0")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    detection_runs: Mapped[list[DetectionRun]] = relationship(back_populates="detector_model")


class DetectionRun(Base):
    """Auditable object-detection execution tied to media content, detector, and thresholds."""

    __tablename__ = "detection_runs"
    __table_args__ = (
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name="valid_detection_run_status",
        ),
        CheckConstraint(
            "confidence_threshold > 0.0 AND confidence_threshold < 1.0",
            name="valid_detection_conf_threshold",
        ),
        CheckConstraint(
            "iou_threshold > 0.0 AND iou_threshold <= 1.0",
            name="valid_detection_iou_threshold",
        ),
        CheckConstraint("max_detections >= 1", name="valid_detection_max_detections"),
        CheckConstraint("detection_count >= 0", name="valid_detection_count"),
        Index(
            "ix_uq_detection_runs_ready_dedup",
            "media_asset_id",
            "detector_model_id",
            "source_media_checksum",
            "detection_config_fingerprint",
            unique=True,
            sqlite_where=text("processing_status = 'ready'"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    detector_model_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("detector_models.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    source_media_checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    detection_config_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    iou_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    max_detections: Mapped[int] = mapped_column(Integer, nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", index=True
    )
    detection_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    media_asset: Mapped[MediaAsset] = relationship(back_populates="detection_runs")
    detector_model: Mapped[DetectorModel] = relationship(back_populates="detection_runs")
    regions: Mapped[list[MediaRegion]] = relationship(
        back_populates="detection_run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class MediaRegion(Base):
    """Canonical pixel bounding-box region within a parent image (detected or manual)."""

    __tablename__ = "media_regions"
    __table_args__ = (
        CheckConstraint(
            "region_type IN ('detected', 'manual')",
            name="valid_region_type",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="valid_region_confidence",
        ),
        CheckConstraint(
            "x1 >= 0.0 AND y1 >= 0.0 AND x2 > x1 AND y2 > y1",
            name="valid_pixel_bbox",
        ),
        CheckConstraint(
            "normalized_x1 >= 0.0 AND normalized_y1 >= 0.0 AND "
            "normalized_x2 <= 1.0 AND normalized_y2 <= 1.0 AND "
            "normalized_x2 > normalized_x1 AND normalized_y2 > normalized_y1",
            name="valid_normalized_bbox",
        ),
        CheckConstraint("area_pixels > 0.0", name="region_area_positive"),
        CheckConstraint(
            "source_width > 0 AND source_height > 0",
            name="region_source_dims_pos",
        ),
        Index("ix_media_regions_fingerprint", "region_fingerprint"),
        Index("ix_media_regions_parent_label", "parent_media_asset_id", "class_label"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    parent_media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    detection_run_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("detection_runs.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    region_type: Mapped[str] = mapped_column(String(32), nullable=False)
    class_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    class_label: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    normalized_x1: Mapped[float] = mapped_column(Float, nullable=False)
    normalized_y1: Mapped[float] = mapped_column(Float, nullable=False)
    normalized_x2: Mapped[float] = mapped_column(Float, nullable=False)
    normalized_y2: Mapped[float] = mapped_column(Float, nullable=False)
    area_pixels: Mapped[float] = mapped_column(Float, nullable=False)
    source_width: Mapped[int] = mapped_column(Integer, nullable=False)
    source_height: Mapped[int] = mapped_column(Integer, nullable=False)
    region_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    parent_media_asset: Mapped[MediaAsset] = relationship(back_populates="regions")
    detection_run: Mapped[DetectionRun | None] = relationship(back_populates="regions")
    embeddings: Mapped[list[RegionEmbedding]] = relationship(
        back_populates="region",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    index_entries: Mapped[list[VectorIndexEntry]] = relationship(
        back_populates="region",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class RegionEmbedding(Base):
    """Normalized Float32 embedding generated for a canonical image region crop."""

    __tablename__ = "region_embeddings"
    __table_args__ = (
        CheckConstraint("embedding_dimension > 0", name="region_embedding_dim_positive"),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name="valid_region_embedding_status",
        ),
        CheckConstraint(
            "inference_precision IN ('fp32', 'fp16')",
            name="valid_region_inference_precision",
        ),
        CheckConstraint(
            "crop_padding_ratio >= 0.0 AND crop_padding_ratio <= 0.5",
            name="pad_bounds",
        ),
        UniqueConstraint("region_id", "model_id", name="uq_region_embeddings_region_model"),
        Index("ix_region_embeddings_model_status", "model_id", "processing_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    region_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_regions.id", ondelete="CASCADE"),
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
    crop_padding_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=0.05)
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

    region: Mapped[MediaRegion] = relationship(back_populates="embeddings")
    model: Mapped[MLModel] = relationship()
    index_entries: Mapped[list[VectorIndexEntry]] = relationship(
        back_populates="region_embedding",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class VideoMetadata(Base):
    """Technical FFprobe metadata for a validated local video MediaAsset."""

    __tablename__ = "video_metadata"
    __table_args__ = (
        CheckConstraint("duration_ms > 0", name="video_duration_positive"),
        CheckConstraint("width > 0 AND height > 0", name="video_dims_positive"),
        CheckConstraint("start_time_ms >= 0", name="video_start_time_non_negative"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    video_codec: Mapped[str] = mapped_column(String(64), nullable=False)
    container_format: Mapped[str] = mapped_column(String(128), nullable=False)
    average_frame_rate: Mapped[str] = mapped_column(String(32), nullable=False, default="0/0")
    nominal_frame_rate: Mapped[str] = mapped_column(String(32), nullable=False, default="0/0")
    time_base: Mapped[str] = mapped_column(String(32), nullable=False, default="1/1000")
    start_time_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    has_audio: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    rotation: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_variable_frame_rate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    media_asset: Mapped[MediaAsset] = relationship(back_populates="video_metadata")


class VideoProcessingRun(Base):
    """Auditable FFmpeg frame-sampling and temporal segmentation execution run."""

    __tablename__ = "video_processing_runs"
    __table_args__ = (
        CheckConstraint(
            "sampling_strategy IN ('uniform', 'scene_change')",
            name="valid_video_sampling_strategy",
        ),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name="valid_video_run_status",
        ),
        CheckConstraint("maximum_frames >= 1", name="video_max_frames_positive"),
        CheckConstraint("segment_window_ms >= 500", name="video_seg_window_positive"),
        CheckConstraint("segment_stride_ms >= 250", name="video_seg_stride_positive"),
        CheckConstraint("total_frames >= 0", name="video_total_frames_non_negative"),
        CheckConstraint("processed_frames >= 0", name="video_processed_frames_non_negative"),
        CheckConstraint("failed_frames >= 0", name="video_failed_frames_non_negative"),
        Index(
            "ix_uq_video_runs_ready_dedup",
            "media_asset_id",
            "source_checksum",
            "sampling_config_fingerprint",
            unique=True,
            sqlite_where=text("processing_status = 'ready'"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    sampling_strategy: Mapped[str] = mapped_column(String(32), nullable=False)
    sampling_config_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    sampling_interval_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    maximum_frames: Mapped[int] = mapped_column(Integer, nullable=False)
    scene_threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    segment_window_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    segment_stride_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", index=True
    )
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    media_asset: Mapped[MediaAsset] = relationship(back_populates="video_processing_runs")
    frames: Mapped[list[VideoFrame]] = relationship(
        back_populates="processing_run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    segments: Mapped[list[VideoSegment]] = relationship(
        back_populates="processing_run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class VideoFrame(Base):
    """Sampled video keyframe record tied to exact PTS timestamp and lightweight thumbnail."""

    __tablename__ = "video_frames"
    __table_args__ = (
        CheckConstraint("frame_number >= 0", name="frame_number_non_negative"),
        CheckConstraint("timestamp_ms >= 0", name="frame_timestamp_non_negative"),
        CheckConstraint("width > 0 AND height > 0", name="frame_dims_positive"),
        UniqueConstraint("processing_run_id", "frame_number", name="uq_video_frames_run_frame_num"),
        UniqueConstraint("processing_run_id", "timestamp_ms", name="uq_video_frames_run_timestamp"),
        Index("ix_video_frames_fingerprint", "frame_fingerprint"),
        Index("ix_video_frames_media_ts", "media_asset_id", "timestamp_ms"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    processing_run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("video_processing_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    thumbnail_relative_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    frame_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    media_asset: Mapped[MediaAsset] = relationship()
    processing_run: Mapped[VideoProcessingRun] = relationship(back_populates="frames")
    embeddings: Mapped[list[VideoFrameEmbedding]] = relationship(
        back_populates="video_frame",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    index_entries: Mapped[list[VectorIndexEntry]] = relationship(
        back_populates="video_frame",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class VideoFrameEmbedding(Base):
    """Normalized Float32 CLIP embedding persisted for one sampled video frame."""

    __tablename__ = "video_frame_embeddings"
    __table_args__ = (
        CheckConstraint("embedding_dimension > 0", name="frame_embedding_dim_positive"),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name="valid_frame_embedding_status",
        ),
        CheckConstraint(
            "inference_precision IN ('fp32', 'fp16')",
            name="valid_frame_inference_precision",
        ),
        UniqueConstraint(
            "video_frame_id", "model_id", name="uq_video_frame_embeddings_frame_model"
        ),
        Index("ix_video_frame_embeddings_model_status", "model_id", "processing_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    video_frame_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("video_frames.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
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
    frame_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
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

    video_frame: Mapped[VideoFrame] = relationship(back_populates="embeddings")
    media_asset: Mapped[MediaAsset] = relationship()
    model: Mapped[MLModel] = relationship()
    index_entries: Mapped[list[VectorIndexEntry]] = relationship(
        back_populates="video_frame_embedding",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class VideoSegment(Base):
    """Temporal sliding-window segment grouping sampled frames inside a video."""

    __tablename__ = "video_segments"
    __table_args__ = (
        CheckConstraint("segment_index >= 0", name="segment_index_non_negative"),
        CheckConstraint("start_timestamp_ms >= 0", name="segment_start_non_negative"),
        CheckConstraint("end_timestamp_ms >= start_timestamp_ms", name="segment_end_ge_start"),
        CheckConstraint("frame_count >= 1", name="segment_frame_count_positive"),
        UniqueConstraint("processing_run_id", "segment_index", name="uq_video_segments_run_index"),
        Index(
            "ix_video_segments_media_span",
            "media_asset_id",
            "start_timestamp_ms",
            "end_timestamp_ms",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    processing_run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("video_processing_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_timestamp_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_timestamp_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    segment_strategy: Mapped[str] = mapped_column(
        String(64), nullable=False, default="fixed_window"
    )
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False)
    segment_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )

    media_asset: Mapped[MediaAsset] = relationship()
    processing_run: Mapped[VideoProcessingRun] = relationship(back_populates="segments")
    embeddings: Mapped[list[VideoSegmentEmbedding]] = relationship(
        back_populates="video_segment",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    index_entries: Mapped[list[VectorIndexEntry]] = relationship(
        back_populates="video_segment",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class VideoSegmentEmbedding(Base):
    """Mean-pooled Float32 vector summarizing one VideoSegment."""

    __tablename__ = "video_segment_embeddings"
    __table_args__ = (
        CheckConstraint("embedding_dimension > 0", name="segment_embedding_dim_positive"),
        CheckConstraint("aggregation_strategy IN ('mean_pool')", name="valid_segment_agg_strategy"),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name="valid_segment_embedding_status",
        ),
        UniqueConstraint(
            "video_segment_id",
            "model_id",
            "aggregation_strategy",
            name="uq_video_segment_embeddings_seg_model_agg",
        ),
        Index("ix_video_segment_embeddings_model_status", "model_id", "processing_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    video_segment_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("video_segments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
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
    aggregation_strategy: Mapped[str] = mapped_column(
        String(32), nullable=False, default="mean_pool"
    )
    embedding_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    preprocessing_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    relative_embedding_path: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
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

    video_segment: Mapped[VideoSegment] = relationship(back_populates="embeddings")
    media_asset: Mapped[MediaAsset] = relationship()
    model: Mapped[MLModel] = relationship()
    index_entries: Mapped[list[VectorIndexEntry]] = relationship(
        back_populates="video_segment_embedding",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class VectorIndex(Base):
    """Domain-isolated persistent FAISS/NumPy vector index metadata and lifecycle state."""

    __tablename__ = "vector_indexes"
    __table_args__ = (
        CheckConstraint("scope_type IN ('global', 'dataset')", name="valid_scope_type"),
        CheckConstraint(
            "(scope_type = 'global' AND dataset_id IS NULL) OR "
            "(scope_type = 'dataset' AND dataset_id IS NOT NULL)",
            name="valid_scope_dataset_binding",
        ),
        CheckConstraint("backend_type IN ('faiss', 'numpy')", name="valid_backend_type"),
        CheckConstraint(
            "status IN ('unbuilt', 'building', 'ready', 'stale', 'failed', 'corrupted')",
            name="valid_index_status",
        ),
        CheckConstraint("embedding_dimension > 0", name="index_dim_positive"),
        CheckConstraint("index_version >= 1", name="index_version_positive"),
        CheckConstraint("vector_count >= 0", name="vector_count_non_negative"),
        CheckConstraint(
            "index_domain IN ('image', 'region', 'video_frame', 'video_segment')",
            name="valid_index_domain",
        ),
        Index(
            "ix_uq_vector_indexes_global_scope",
            "model_id",
            "index_domain",
            "backend_type",
            unique=True,
            sqlite_where=text("scope_type = 'global'"),
        ),
        Index(
            "ix_uq_vector_indexes_dataset_scope",
            "model_id",
            "index_domain",
            "dataset_id",
            "backend_type",
            unique=True,
            sqlite_where=text("scope_type = 'dataset'"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    model_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("ml_models.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    index_name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    index_domain: Mapped[str] = mapped_column(String(32), nullable=False, default="image")
    scope_type: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    backend_type: Mapped[str] = mapped_column(String(32), nullable=False)
    index_type: Mapped[str] = mapped_column(String(64), nullable=False)
    similarity_metric: Mapped[str] = mapped_column(String(32), nullable=False, default="cosine_ip")
    embedding_dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    index_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    active_generation: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vector_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    relative_index_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    index_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    manifest_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="unbuilt", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )
    last_built_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    error_summary: Mapped[str | None] = mapped_column(Text, nullable=True)

    model: Mapped[MLModel] = relationship()
    dataset: Mapped[Dataset | None] = relationship()
    entries: Mapped[list[VectorIndexEntry]] = relationship(
        back_populates="vector_index",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class VectorIndexEntry(Base):
    """Stable signed 64-bit vector ID map isolating global, region, frame, and segment spaces."""

    __tablename__ = "vector_index_entries"
    __table_args__ = (
        CheckConstraint(
            "sync_state IN ('synced', 'pending', 'stale', 'removed')",
            name="valid_entry_sync_state",
        ),
        CheckConstraint(
            "("
            "media_embedding_id IS NOT NULL AND region_embedding_id IS NULL AND "
            "region_id IS NULL AND video_frame_embedding_id IS NULL AND "
            "video_frame_id IS NULL AND video_segment_embedding_id IS NULL AND "
            "video_segment_id IS NULL"
            ") OR ("
            "media_embedding_id IS NULL AND region_embedding_id IS NOT NULL AND "
            "region_id IS NOT NULL AND video_frame_embedding_id IS NULL AND "
            "video_frame_id IS NULL AND video_segment_embedding_id IS NULL AND "
            "video_segment_id IS NULL"
            ") OR ("
            "media_embedding_id IS NULL AND region_embedding_id IS NULL AND "
            "region_id IS NULL AND video_frame_embedding_id IS NOT NULL AND "
            "video_frame_id IS NOT NULL AND video_segment_embedding_id IS NULL AND "
            "video_segment_id IS NULL"
            ") OR ("
            "media_embedding_id IS NULL AND region_embedding_id IS NULL AND "
            "region_id IS NULL AND video_frame_embedding_id IS NULL AND "
            "video_frame_id IS NULL AND video_segment_embedding_id IS NOT NULL AND "
            "video_segment_id IS NOT NULL"
            ")",
            name="valid_entry_target_domain",
        ),
        Index("ix_vector_index_entries_index_sync", "index_id", "sync_state"),
        Index(
            "ix_uq_vector_index_entries_image_emb",
            "index_id",
            "media_embedding_id",
            unique=True,
            sqlite_where=text("media_embedding_id IS NOT NULL"),
        ),
        Index(
            "ix_uq_vector_index_entries_region_emb",
            "index_id",
            "region_embedding_id",
            unique=True,
            sqlite_where=text("region_embedding_id IS NOT NULL"),
        ),
        Index(
            "ix_uq_vector_index_entries_video_frame_emb",
            "index_id",
            "video_frame_embedding_id",
            unique=True,
            sqlite_where=text("video_frame_embedding_id IS NOT NULL"),
        ),
        Index(
            "ix_uq_vector_index_entries_video_seg_emb",
            "index_id",
            "video_segment_embedding_id",
            unique=True,
            sqlite_where=text("video_segment_embedding_id IS NOT NULL"),
        ),
        {"sqlite_autoincrement": True},
    )

    vector_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    index_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("vector_indexes.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    media_embedding_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("media_embeddings.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    region_embedding_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("region_embeddings.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    region_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("media_regions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    video_frame_embedding_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("video_frame_embeddings.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    video_frame_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("video_frames.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    video_segment_embedding_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("video_segment_embeddings.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    video_segment_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("video_segments.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    embedding_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    sync_state: Mapped[str] = mapped_column(String(32), nullable=False, default="synced")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    vector_index: Mapped[VectorIndex] = relationship(back_populates="entries")
    media_embedding: Mapped[MediaEmbedding | None] = relationship(back_populates="index_entries")
    region_embedding: Mapped[RegionEmbedding | None] = relationship(back_populates="index_entries")
    region: Mapped[MediaRegion | None] = relationship(back_populates="index_entries")
    video_frame_embedding: Mapped[VideoFrameEmbedding | None] = relationship(
        back_populates="index_entries"
    )
    video_frame: Mapped[VideoFrame | None] = relationship(back_populates="index_entries")
    video_segment_embedding: Mapped[VideoSegmentEmbedding | None] = relationship(
        back_populates="index_entries"
    )
    video_segment: Mapped[VideoSegment | None] = relationship(back_populates="index_entries")
    media_asset: Mapped[MediaAsset] = relationship()


class LexicalDocument(Base):
    """Synchronized relational mirror of searchable text fields and FTS5 row provenance."""

    __tablename__ = "lexical_documents"
    __table_args__ = (
        CheckConstraint("media_type IN ('image', 'video')", name="valid_lexical_media_type"),
        CheckConstraint("sync_status IN ('synced', 'stale')", name="valid_lexical_sync_status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    media_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("media_assets.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    media_type: Mapped[str] = mapped_column(String(32), nullable=False)
    original_filename: Mapped[str] = mapped_column(Text, nullable=False, default="")
    captions_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    detector_labels_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    dataset_names_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    video_metadata_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    user_descriptions_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    field_provenance_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    document_checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    fts_rowid: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    sync_status: Mapped[str] = mapped_column(String(32), nullable=False, default="synced")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    media_asset: Mapped[MediaAsset] = relationship(back_populates="lexical_document")


class LexicalIndexState(Base):
    """Persistent status, checksum, and lifecycle state of the local sparse lexical index."""

    __tablename__ = "lexical_index_state"
    __table_args__ = (
        CheckConstraint(
            "backend_type IN ('sqlite_fts5', 'python_bm25_fallback')",
            name="valid_lexical_backend_type",
        ),
        CheckConstraint(
            "status IN ('unbuilt', 'ready', 'stale', 'corrupted')",
            name="valid_lexical_index_status",
        ),
        CheckConstraint("total_documents >= 0", name="lexical_total_docs_non_negative"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default="default")
    backend_type: Mapped[str] = mapped_column(String(32), nullable=False, default="sqlite_fts5")
    tokenizer_name: Mapped[str] = mapped_column(
        String(64), nullable=False, default="unicode61 remove_diacritics 2"
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="unbuilt")
    total_documents: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    index_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    field_weights_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    last_rebuilt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    error_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )


class TrainingRunRecord(Base):
    """Auditable Phase 10 domain-adaptation training or smoke-test run metadata."""

    __tablename__ = "training_runs"
    __table_args__ = (
        CheckConstraint(
            "adaptation_level IN ("
            "'baseline_frozen', 'projection', 'lora', 'partial_finetune', 'full_finetune')",
            name="valid_training_adaptation_level",
        ),
        CheckConstraint(
            "adapter_type IN ('identity', 'linear', 'residual', 'mlp', 'lora', 'full')",
            name="valid_training_adapter_type",
        ),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'interrupted', 'blocked', 'failed')",
            name="valid_training_run_status",
        ),
        CheckConstraint("trainable_params >= 0", name="trainable_params_non_negative"),
        CheckConstraint("frozen_params >= 0", name="frozen_params_non_negative"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    run_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    adaptation_level: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    adapter_type: Mapped[str] = mapped_column(String(32), nullable=False)
    base_model_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("ml_models.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    base_model_identifier: Mapped[str] = mapped_column(String(255), nullable=False)
    base_model_revision: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending", index=True)
    readiness_status: Mapped[str] = mapped_column(String(64), nullable=False)
    trainable_params: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    frozen_params: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    best_epoch: Mapped[int | None] = mapped_column(Integer, nullable=True)
    best_step: Mapped[int | None] = mapped_column(Integer, nullable=True)
    best_val_metric: Mapped[float | None] = mapped_column(Float, nullable=True)
    best_checkpoint_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    checkpoint_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    random_seed: Mapped[int] = mapped_column(Integer, nullable=False, default=42)
    error_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    base_model: Mapped[MLModel | None] = relationship(foreign_keys=[base_model_id])
    adapted_versions: Mapped[list[AdaptedModelVersion]] = relationship(
        back_populates="training_run"
    )


class AdaptedModelVersion(Base):
    """Versioned adapted/fine-tuned model provenance linked to isolated MLModel space."""

    __tablename__ = "adapted_model_versions"
    __table_args__ = (
        CheckConstraint(
            "adaptation_level IN ("
            "'baseline_frozen', 'projection', 'lora', 'partial_finetune', 'full_finetune')",
            name="valid_adapted_model_level",
        ),
        CheckConstraint(
            "adapter_type IN ('identity', 'linear', 'residual', 'mlp', 'lora', 'full')",
            name="valid_adapted_model_type",
        ),
        CheckConstraint(
            "lifecycle_status IN ("
            "'experimental', 'validated', 'promoted', 'rejected', 'rolled_back')",
            name="valid_adapted_lifecycle_status",
        ),
        Index(
            "ix_uq_adapted_model_versions_single_promoted",
            "is_active_promoted",
            unique=True,
            sqlite_where=text("is_active_promoted = 1"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    ml_model_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("ml_models.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    parent_ml_model_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("ml_models.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )
    training_run_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("training_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    adaptation_level: Mapped[str] = mapped_column(String(32), nullable=False)
    adapter_type: Mapped[str] = mapped_column(String(32), nullable=False)
    lifecycle_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="experimental", index=True
    )
    adapter_checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    checkpoint_relative_path: Mapped[str] = mapped_column(String(512), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False)
    validation_metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    resource_requirements_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    is_active_promoted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    ml_model: Mapped[MLModel] = relationship(foreign_keys=[ml_model_id])
    parent_ml_model: Mapped[MLModel | None] = relationship(foreign_keys=[parent_ml_model_id])
    training_run: Mapped[TrainingRunRecord | None] = relationship(back_populates="adapted_versions")
