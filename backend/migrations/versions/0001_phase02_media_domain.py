"""Phase 02 media, dataset, caption, and processing job tables.

Revision ID: 0001_phase02_media_domain
Revises:
Create Date: 2026-12-22 15:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_phase02_media_domain"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("source", sa.String(length=255), nullable=False),
        sa.Column("source_version", sa.String(length=64), nullable=True),
        sa.Column("license_information", sa.Text(), nullable=True),
        sa.Column("dataset_type", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "dataset_type IN ('local_folder', 'caption_manifest', 'mixed', 'custom')",
            name=op.f("ck_datasets_valid_dataset_type"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_datasets")),
        sa.UniqueConstraint("name", name=op.f("uq_datasets_name")),
    )
    with op.batch_alter_table("datasets", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_datasets_name"), ["name"], unique=True)

    op.create_table(
        "media_assets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("stored_filename", sa.String(length=255), nullable=False),
        sa.Column("relative_storage_path", sa.String(length=512), nullable=False),
        sa.Column("thumbnail_path", sa.String(length=512), nullable=True),
        sa.Column("media_type", sa.String(length=32), nullable=False),
        sa.Column("mime_type", sa.String(length=64), nullable=False),
        sa.Column("file_extension", sa.String(length=16), nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256_hash", sa.String(length=64), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("source_reference", sa.String(length=512), nullable=True),
        sa.Column("processing_status", sa.String(length=32), nullable=False),
        sa.Column("processing_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("file_size_bytes > 0", name=op.f("ck_media_assets_file_size_positive")),
        sa.CheckConstraint("width > 0", name=op.f("ck_media_assets_width_positive")),
        sa.CheckConstraint("height > 0", name=op.f("ck_media_assets_height_positive")),
        sa.CheckConstraint(
            "duration_ms IS NULL OR duration_ms >= 0",
            name=op.f("ck_media_assets_duration_non_negative"),
        ),
        sa.CheckConstraint(
            "media_type IN ('image', 'video')",
            name=op.f("ck_media_assets_valid_media_type"),
        ),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name=op.f("ck_media_assets_valid_processing_status"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_media_assets")),
        sa.UniqueConstraint(
            "relative_storage_path", name=op.f("uq_media_assets_relative_storage_path")
        ),
        sa.UniqueConstraint("sha256_hash", name=op.f("uq_media_assets_sha256_hash")),
        sa.UniqueConstraint("stored_filename", name=op.f("uq_media_assets_stored_filename")),
    )
    with op.batch_alter_table("media_assets", schema=None) as batch_op:
        batch_op.create_index("ix_media_assets_created_at", ["created_at"], unique=False)
        batch_op.create_index(
            batch_op.f("ix_media_assets_processing_status"), ["processing_status"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_media_assets_sha256_hash"), ["sha256_hash"], unique=True
        )
        batch_op.create_index(
            batch_op.f("ix_media_assets_source_type"), ["source_type"], unique=False
        )
        batch_op.create_index(
            "ix_media_assets_type_status", ["media_type", "processing_status"], unique=False
        )

    op.create_table(
        "processing_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("job_type", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("total_items", sa.Integer(), nullable=False),
        sa.Column("processed_items", sa.Integer(), nullable=False),
        sa.Column("successful_items", sa.Integer(), nullable=False),
        sa.Column("failed_items", sa.Integer(), nullable=False),
        sa.Column("skipped_items", sa.Integer(), nullable=False),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "total_items >= 0", name=op.f("ck_processing_jobs_total_items_non_negative")
        ),
        sa.CheckConstraint(
            "processed_items >= 0",
            name=op.f("ck_processing_jobs_processed_items_non_negative"),
        ),
        sa.CheckConstraint(
            "successful_items >= 0",
            name=op.f("ck_processing_jobs_successful_items_non_negative"),
        ),
        sa.CheckConstraint(
            "failed_items >= 0",
            name=op.f("ck_processing_jobs_failed_items_non_negative"),
        ),
        sa.CheckConstraint(
            "skipped_items >= 0",
            name=op.f("ck_processing_jobs_skipped_items_non_negative"),
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'completed_with_errors', 'failed')",
            name=op.f("ck_processing_jobs_valid_job_status"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_processing_jobs")),
    )
    with op.batch_alter_table("processing_jobs", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_processing_jobs_job_type"), ["job_type"], unique=False)
        batch_op.create_index(batch_op.f("ix_processing_jobs_status"), ["status"], unique=False)

    op.create_table(
        "dataset_assets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("external_sample_id", sa.String(length=255), nullable=True),
        sa.Column("split", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "split IN ('train', 'validation', 'test', 'unspecified')",
            name=op.f("ck_dataset_assets_valid_split"),
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_dataset_assets_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_dataset_assets_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_dataset_assets")),
        sa.UniqueConstraint(
            "dataset_id",
            "media_asset_id",
            "split",
            name="uq_dataset_assets_dataset_media_split",
        ),
    )
    with op.batch_alter_table("dataset_assets", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_dataset_assets_dataset_id"), ["dataset_id"], unique=False
        )
        batch_op.create_index(
            "ix_dataset_assets_dataset_split", ["dataset_id", "split"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_dataset_assets_media_asset_id"), ["media_asset_id"], unique=False
        )
        batch_op.create_index(batch_op.f("ix_dataset_assets_split"), ["split"], unique=False)

    op.create_table(
        "media_captions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("dataset_asset_id", sa.String(length=36), nullable=True),
        sa.Column("caption", sa.Text(), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "length(trim(caption)) > 0", name=op.f("ck_media_captions_caption_non_empty")
        ),
        sa.ForeignKeyConstraint(
            ["dataset_asset_id"],
            ["dataset_assets.id"],
            name=op.f("fk_media_captions_dataset_asset_id_dataset_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_media_captions_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_media_captions")),
    )
    with op.batch_alter_table("media_captions", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_media_captions_dataset_asset_id"), ["dataset_asset_id"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_media_captions_media_asset_id"), ["media_asset_id"], unique=False
        )


def downgrade() -> None:
    op.drop_table("media_captions")
    op.drop_table("dataset_assets")
    op.drop_table("processing_jobs")
    op.drop_table("media_assets")
    op.drop_table("datasets")
