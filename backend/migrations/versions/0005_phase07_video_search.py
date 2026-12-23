"""Phase 07 video metadata, sampling runs, frames, segments, embeddings, and domain indexes.

Revision ID: 0005_phase07_video_search
Revises: 0004_phase05_object_regions
Create Date: 2026-12-22 22:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_phase07_video_search"
down_revision: str | Sequence[str] | None = "0004_phase05_object_regions"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "video_metadata",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("video_codec", sa.String(length=64), nullable=False),
        sa.Column("container_format", sa.String(length=128), nullable=False),
        sa.Column("average_frame_rate", sa.String(length=32), nullable=False),
        sa.Column("nominal_frame_rate", sa.String(length=32), nullable=False),
        sa.Column("time_base", sa.String(length=32), nullable=False),
        sa.Column("start_time_ms", sa.Integer(), nullable=False),
        sa.Column("has_audio", sa.Boolean(), nullable=False),
        sa.Column("rotation", sa.Integer(), nullable=False),
        sa.Column("is_variable_frame_rate", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "duration_ms > 0",
            name=op.f("ck_video_metadata_video_duration_positive"),
        ),
        sa.CheckConstraint(
            "width > 0 AND height > 0",
            name=op.f("ck_video_metadata_video_dims_positive"),
        ),
        sa.CheckConstraint(
            "start_time_ms >= 0",
            name=op.f("ck_video_metadata_video_start_time_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_video_metadata_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_video_metadata")),
        sa.UniqueConstraint("media_asset_id", name=op.f("uq_video_metadata_media_asset_id")),
    )
    with op.batch_alter_table("video_metadata", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_video_metadata_media_asset_id"),
            ["media_asset_id"],
            unique=True,
        )

    op.create_table(
        "video_processing_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("source_checksum", sa.String(length=64), nullable=False),
        sa.Column("sampling_strategy", sa.String(length=32), nullable=False),
        sa.Column("sampling_config_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("sampling_interval_ms", sa.Integer(), nullable=True),
        sa.Column("maximum_frames", sa.Integer(), nullable=False),
        sa.Column("scene_threshold", sa.Float(), nullable=True),
        sa.Column("segment_window_ms", sa.Integer(), nullable=False),
        sa.Column("segment_stride_ms", sa.Integer(), nullable=False),
        sa.Column("processing_status", sa.String(length=32), nullable=False),
        sa.Column("total_frames", sa.Integer(), nullable=False),
        sa.Column("processed_frames", sa.Integer(), nullable=False),
        sa.Column("failed_frames", sa.Integer(), nullable=False),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "sampling_strategy IN ('uniform', 'scene_change')",
            name=op.f("ck_video_processing_runs_valid_video_sampling_strategy"),
        ),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name=op.f("ck_video_processing_runs_valid_video_run_status"),
        ),
        sa.CheckConstraint(
            "maximum_frames >= 1",
            name=op.f("ck_video_processing_runs_video_max_frames_positive"),
        ),
        sa.CheckConstraint(
            "segment_window_ms >= 500",
            name=op.f("ck_video_processing_runs_video_seg_window_positive"),
        ),
        sa.CheckConstraint(
            "segment_stride_ms >= 250",
            name=op.f("ck_video_processing_runs_video_seg_stride_positive"),
        ),
        sa.CheckConstraint(
            "total_frames >= 0",
            name=op.f("ck_video_processing_runs_video_total_frames_non_negative"),
        ),
        sa.CheckConstraint(
            "processed_frames >= 0",
            name=op.f("ck_video_processing_runs_video_processed_frames_non_negative"),
        ),
        sa.CheckConstraint(
            "failed_frames >= 0",
            name=op.f("ck_video_processing_runs_video_failed_frames_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_video_processing_runs_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_video_processing_runs")),
    )
    with op.batch_alter_table("video_processing_runs", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_video_processing_runs_media_asset_id"),
            ["media_asset_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_processing_runs_processing_status"),
            ["processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_processing_runs_source_checksum"),
            ["source_checksum"],
            unique=False,
        )
        batch_op.create_index(
            "ix_uq_video_runs_ready_dedup",
            ["media_asset_id", "source_checksum", "sampling_config_fingerprint"],
            unique=True,
            sqlite_where=sa.text("processing_status = 'ready'"),
        )

    op.create_table(
        "video_frames",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("processing_run_id", sa.String(length=36), nullable=False),
        sa.Column("frame_number", sa.Integer(), nullable=False),
        sa.Column("timestamp_ms", sa.Integer(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("thumbnail_relative_path", sa.String(length=512), nullable=True),
        sa.Column("frame_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "frame_number >= 0",
            name=op.f("ck_video_frames_frame_number_non_negative"),
        ),
        sa.CheckConstraint(
            "timestamp_ms >= 0",
            name=op.f("ck_video_frames_frame_timestamp_non_negative"),
        ),
        sa.CheckConstraint(
            "width > 0 AND height > 0",
            name=op.f("ck_video_frames_frame_dims_positive"),
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_video_frames_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["processing_run_id"],
            ["video_processing_runs.id"],
            name=op.f("fk_video_frames_processing_run_id_video_processing_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_video_frames")),
        sa.UniqueConstraint(
            "processing_run_id",
            "frame_number",
            name="uq_video_frames_run_frame_num",
        ),
        sa.UniqueConstraint(
            "processing_run_id",
            "timestamp_ms",
            name="uq_video_frames_run_timestamp",
        ),
    )
    with op.batch_alter_table("video_frames", schema=None) as batch_op:
        batch_op.create_index("ix_video_frames_fingerprint", ["frame_fingerprint"], unique=False)
        batch_op.create_index(
            batch_op.f("ix_video_frames_media_asset_id"),
            ["media_asset_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_video_frames_media_ts",
            ["media_asset_id", "timestamp_ms"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_frames_processing_run_id"),
            ["processing_run_id"],
            unique=False,
        )

    op.create_table(
        "video_frame_embeddings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("video_frame_id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("model_id", sa.String(length=36), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("dtype", sa.String(length=16), nullable=False),
        sa.Column("normalized", sa.Boolean(), nullable=False),
        sa.Column("relative_embedding_path", sa.String(length=512), nullable=False),
        sa.Column("source_sha256_hash", sa.String(length=64), nullable=False),
        sa.Column("frame_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("embedding_checksum", sa.String(length=64), nullable=False),
        sa.Column("preprocessing_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("processing_status", sa.String(length=32), nullable=False),
        sa.Column("processing_error", sa.Text(), nullable=True),
        sa.Column("inference_device", sa.String(length=32), nullable=False),
        sa.Column("inference_precision", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "embedding_dimension > 0",
            name=op.f("ck_video_frame_embeddings_frame_embedding_dim_positive"),
        ),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name=op.f("ck_video_frame_embeddings_valid_frame_embedding_status"),
        ),
        sa.CheckConstraint(
            "inference_precision IN ('fp32', 'fp16')",
            name=op.f("ck_video_frame_embeddings_valid_frame_inference_precision"),
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_video_frame_embeddings_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["ml_models.id"],
            name=op.f("fk_video_frame_embeddings_model_id_ml_models"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["video_frame_id"],
            ["video_frames.id"],
            name=op.f("fk_video_frame_embeddings_video_frame_id_video_frames"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_video_frame_embeddings")),
        sa.UniqueConstraint(
            "relative_embedding_path",
            name=op.f("uq_video_frame_embeddings_relative_embedding_path"),
        ),
        sa.UniqueConstraint(
            "video_frame_id",
            "model_id",
            name="uq_video_frame_embeddings_frame_model",
        ),
    )
    with op.batch_alter_table("video_frame_embeddings", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_video_frame_embeddings_media_asset_id"),
            ["media_asset_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_frame_embeddings_model_id"),
            ["model_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_video_frame_embeddings_model_status",
            ["model_id", "processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_frame_embeddings_processing_status"),
            ["processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_frame_embeddings_source_sha256_hash"),
            ["source_sha256_hash"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_frame_embeddings_video_frame_id"),
            ["video_frame_id"],
            unique=False,
        )

    op.create_table(
        "video_segments",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("processing_run_id", sa.String(length=36), nullable=False),
        sa.Column("segment_index", sa.Integer(), nullable=False),
        sa.Column("start_timestamp_ms", sa.Integer(), nullable=False),
        sa.Column("end_timestamp_ms", sa.Integer(), nullable=False),
        sa.Column("segment_strategy", sa.String(length=64), nullable=False),
        sa.Column("frame_count", sa.Integer(), nullable=False),
        sa.Column("segment_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "segment_index >= 0",
            name=op.f("ck_video_segments_segment_index_non_negative"),
        ),
        sa.CheckConstraint(
            "start_timestamp_ms >= 0",
            name=op.f("ck_video_segments_segment_start_non_negative"),
        ),
        sa.CheckConstraint(
            "end_timestamp_ms >= start_timestamp_ms",
            name=op.f("ck_video_segments_segment_end_ge_start"),
        ),
        sa.CheckConstraint(
            "frame_count >= 1",
            name=op.f("ck_video_segments_segment_frame_count_positive"),
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_video_segments_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["processing_run_id"],
            ["video_processing_runs.id"],
            name=op.f("fk_video_segments_processing_run_id_video_processing_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_video_segments")),
        sa.UniqueConstraint(
            "processing_run_id",
            "segment_index",
            name="uq_video_segments_run_index",
        ),
    )
    with op.batch_alter_table("video_segments", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_video_segments_media_asset_id"),
            ["media_asset_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_video_segments_media_span",
            ["media_asset_id", "start_timestamp_ms", "end_timestamp_ms"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_segments_processing_run_id"),
            ["processing_run_id"],
            unique=False,
        )

    op.create_table(
        "video_segment_embeddings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("video_segment_id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("model_id", sa.String(length=36), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("dtype", sa.String(length=16), nullable=False),
        sa.Column("normalized", sa.Boolean(), nullable=False),
        sa.Column("aggregation_strategy", sa.String(length=32), nullable=False),
        sa.Column("embedding_checksum", sa.String(length=64), nullable=False),
        sa.Column("preprocessing_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("relative_embedding_path", sa.String(length=512), nullable=False),
        sa.Column("processing_status", sa.String(length=32), nullable=False),
        sa.Column("processing_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "embedding_dimension > 0",
            name=op.f("ck_video_segment_embeddings_segment_embedding_dim_positive"),
        ),
        sa.CheckConstraint(
            "aggregation_strategy IN ('mean_pool')",
            name=op.f("ck_video_segment_embeddings_valid_segment_agg_strategy"),
        ),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name=op.f("ck_video_segment_embeddings_valid_segment_embedding_status"),
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_video_segment_embeddings_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["ml_models.id"],
            name=op.f("fk_video_segment_embeddings_model_id_ml_models"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["video_segment_id"],
            ["video_segments.id"],
            name=op.f("fk_video_segment_embeddings_video_segment_id_video_segments"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_video_segment_embeddings")),
        sa.UniqueConstraint(
            "relative_embedding_path",
            name=op.f("uq_video_segment_embeddings_relative_embedding_path"),
        ),
        sa.UniqueConstraint(
            "video_segment_id",
            "model_id",
            "aggregation_strategy",
            name="uq_video_segment_embeddings_seg_model_agg",
        ),
    )
    with op.batch_alter_table("video_segment_embeddings", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_video_segment_embeddings_media_asset_id"),
            ["media_asset_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_segment_embeddings_model_id"),
            ["model_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_video_segment_embeddings_model_status",
            ["model_id", "processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_segment_embeddings_processing_status"),
            ["processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_video_segment_embeddings_video_segment_id"),
            ["video_segment_id"],
            unique=False,
        )

    # Extend vector_indexes domain check constraint to include video_frame and video_segment
    with op.batch_alter_table("vector_indexes", schema=None, recreate="always") as batch_op:
        batch_op.drop_constraint(op.f("ck_vector_indexes_valid_index_domain"), type_="check")
        batch_op.create_check_constraint(
            "valid_index_domain",
            "index_domain IN ('image', 'region', 'video_frame', 'video_segment')",
        )

    # Extend vector_index_entries with nullable video frame/segment targets (4-way strict XOR)
    with op.batch_alter_table(
        "vector_index_entries",
        schema=None,
        recreate="always",
        table_kwargs={"sqlite_autoincrement": True},
    ) as batch_op:
        batch_op.drop_constraint(
            op.f("ck_vector_index_entries_valid_entry_target_domain"),
            type_="check",
        )
        batch_op.add_column(
            sa.Column("video_frame_embedding_id", sa.String(length=36), nullable=True)
        )
        batch_op.add_column(sa.Column("video_frame_id", sa.String(length=36), nullable=True))
        batch_op.add_column(
            sa.Column("video_segment_embedding_id", sa.String(length=36), nullable=True)
        )
        batch_op.add_column(sa.Column("video_segment_id", sa.String(length=36), nullable=True))
        batch_op.create_foreign_key(
            "fk_vector_index_entries_video_frame_emb_id",
            "video_frame_embeddings",
            ["video_frame_embedding_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_foreign_key(
            "fk_vector_index_entries_video_frame_id",
            "video_frames",
            ["video_frame_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_foreign_key(
            "fk_vector_index_entries_video_segment_emb_id",
            "video_segment_embeddings",
            ["video_segment_embedding_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_foreign_key(
            "fk_vector_index_entries_video_segment_id",
            "video_segments",
            ["video_segment_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_check_constraint(
            "valid_entry_target_domain",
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
        )
        batch_op.create_index(
            batch_op.f("ix_vector_index_entries_video_frame_embedding_id"),
            ["video_frame_embedding_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_vector_index_entries_video_frame_id"),
            ["video_frame_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_vector_index_entries_video_segment_embedding_id"),
            ["video_segment_embedding_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_vector_index_entries_video_segment_id"),
            ["video_segment_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_uq_vector_index_entries_video_frame_emb",
            ["index_id", "video_frame_embedding_id"],
            unique=True,
            sqlite_where=sa.text("video_frame_embedding_id IS NOT NULL"),
        )
        batch_op.create_index(
            "ix_uq_vector_index_entries_video_segment_emb",
            ["index_id", "video_segment_embedding_id"],
            unique=True,
            sqlite_where=sa.text("video_segment_embedding_id IS NOT NULL"),
        )


def downgrade() -> None:
    op.execute(
        sa.text(
            "DELETE FROM vector_index_entries "
            "WHERE video_frame_embedding_id IS NOT NULL OR video_segment_embedding_id IS NOT NULL"
        )
    )
    op.execute(
        sa.text("DELETE FROM vector_indexes WHERE index_domain IN ('video_frame', 'video_segment')")
    )

    with op.batch_alter_table(
        "vector_index_entries",
        schema=None,
        recreate="always",
        table_kwargs={"sqlite_autoincrement": True},
    ) as batch_op:
        batch_op.drop_index("ix_uq_vector_index_entries_video_segment_emb")
        batch_op.drop_index("ix_uq_vector_index_entries_video_frame_emb")
        batch_op.drop_index(batch_op.f("ix_vector_index_entries_video_segment_id"))
        batch_op.drop_index(batch_op.f("ix_vector_index_entries_video_segment_embedding_id"))
        batch_op.drop_index(batch_op.f("ix_vector_index_entries_video_frame_id"))
        batch_op.drop_index(batch_op.f("ix_vector_index_entries_video_frame_embedding_id"))
        batch_op.drop_constraint(
            op.f("ck_vector_index_entries_valid_entry_target_domain"),
            type_="check",
        )
        batch_op.drop_constraint("fk_vector_index_entries_video_segment_id", type_="foreignkey")
        batch_op.drop_constraint("fk_vector_index_entries_video_segment_emb_id", type_="foreignkey")
        batch_op.drop_constraint("fk_vector_index_entries_video_frame_id", type_="foreignkey")
        batch_op.drop_constraint("fk_vector_index_entries_video_frame_emb_id", type_="foreignkey")
        batch_op.drop_column("video_segment_id")
        batch_op.drop_column("video_segment_embedding_id")
        batch_op.drop_column("video_frame_id")
        batch_op.drop_column("video_frame_embedding_id")
        batch_op.create_check_constraint(
            "valid_entry_target_domain",
            "(media_embedding_id IS NOT NULL AND region_embedding_id IS NULL "
            "AND region_id IS NULL) "
            "OR (media_embedding_id IS NULL AND region_embedding_id IS NOT NULL "
            "AND region_id IS NOT NULL)",
        )

    with op.batch_alter_table("vector_indexes", schema=None, recreate="always") as batch_op:
        batch_op.drop_constraint(op.f("ck_vector_indexes_valid_index_domain"), type_="check")
        batch_op.create_check_constraint(
            "valid_index_domain",
            "index_domain IN ('image', 'region')",
        )

    op.drop_table("video_segment_embeddings")
    op.drop_table("video_segments")
    op.drop_table("video_frame_embeddings")
    op.drop_table("video_frames")
    op.drop_table("video_processing_runs")
    op.drop_table("video_metadata")
