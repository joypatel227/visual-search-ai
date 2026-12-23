"""Phase 05 detector models, detection runs, media regions, region embeddings, and domain indexes.

Revision ID: 0004_phase05_object_regions
Revises: 0003_phase04_vector_indexes
Create Date: 2026-12-22 17:30:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_phase05_object_regions"
down_revision: str | Sequence[str] | None = "0003_phase04_vector_indexes"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "detector_models",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("model_identifier", sa.String(length=255), nullable=False),
        sa.Column("model_revision", sa.String(length=128), nullable=False),
        sa.Column("architecture", sa.String(length=128), nullable=False),
        sa.Column("num_classes", sa.Integer(), nullable=False),
        sa.Column("model_artifact_reference", sa.String(length=512), nullable=False),
        sa.Column("weights_sha256", sa.String(length=64), nullable=False),
        sa.Column("model_configuration", sa.Text(), nullable=False),
        sa.Column("preprocessing_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("license_name", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "num_classes > 0", name=op.f("ck_detector_models_detector_num_classes_positive")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_detector_models")),
        sa.UniqueConstraint(
            "provider",
            "model_identifier",
            "model_revision",
            "preprocessing_fingerprint",
            "weights_sha256",
            name="uq_detector_models_identity",
        ),
    )
    with op.batch_alter_table("detector_models", schema=None) as batch_op:
        batch_op.create_index(
            "ix_detector_models_identifier_revision",
            ["model_identifier", "model_revision"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_detector_models_model_identifier"),
            ["model_identifier"],
            unique=False,
        )

    op.create_table(
        "detection_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("detector_model_id", sa.String(length=36), nullable=False),
        sa.Column("source_media_checksum", sa.String(length=64), nullable=False),
        sa.Column("detection_config_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("confidence_threshold", sa.Float(), nullable=False),
        sa.Column("iou_threshold", sa.Float(), nullable=False),
        sa.Column("max_detections", sa.Integer(), nullable=False),
        sa.Column("processing_status", sa.String(length=32), nullable=False),
        sa.Column("detection_count", sa.Integer(), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name=op.f("ck_detection_runs_valid_detection_run_status"),
        ),
        sa.CheckConstraint(
            "confidence_threshold > 0.0 AND confidence_threshold < 1.0",
            name=op.f("ck_detection_runs_valid_detection_conf_threshold"),
        ),
        sa.CheckConstraint(
            "iou_threshold > 0.0 AND iou_threshold <= 1.0",
            name=op.f("ck_detection_runs_valid_detection_iou_threshold"),
        ),
        sa.CheckConstraint(
            "max_detections >= 1",
            name=op.f("ck_detection_runs_valid_detection_max_detections"),
        ),
        sa.CheckConstraint(
            "detection_count >= 0",
            name=op.f("ck_detection_runs_valid_detection_count"),
        ),
        sa.ForeignKeyConstraint(
            ["detector_model_id"],
            ["detector_models.id"],
            name=op.f("fk_detection_runs_detector_model_id_detector_models"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_detection_runs_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_detection_runs")),
    )
    with op.batch_alter_table("detection_runs", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_detection_runs_detector_model_id"),
            ["detector_model_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_detection_runs_media_asset_id"),
            ["media_asset_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_detection_runs_processing_status"),
            ["processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_detection_runs_source_media_checksum"),
            ["source_media_checksum"],
            unique=False,
        )
        batch_op.create_index(
            "ix_uq_detection_runs_ready_dedup",
            [
                "media_asset_id",
                "detector_model_id",
                "source_media_checksum",
                "detection_config_fingerprint",
            ],
            unique=True,
            sqlite_where=sa.text("processing_status = 'ready'"),
        )

    op.create_table(
        "media_regions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("parent_media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("detection_run_id", sa.String(length=36), nullable=True),
        sa.Column("region_type", sa.String(length=32), nullable=False),
        sa.Column("class_id", sa.Integer(), nullable=True),
        sa.Column("class_label", sa.String(length=128), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("x1", sa.Float(), nullable=False),
        sa.Column("y1", sa.Float(), nullable=False),
        sa.Column("x2", sa.Float(), nullable=False),
        sa.Column("y2", sa.Float(), nullable=False),
        sa.Column("normalized_x1", sa.Float(), nullable=False),
        sa.Column("normalized_y1", sa.Float(), nullable=False),
        sa.Column("normalized_x2", sa.Float(), nullable=False),
        sa.Column("normalized_y2", sa.Float(), nullable=False),
        sa.Column("area_pixels", sa.Float(), nullable=False),
        sa.Column("source_width", sa.Integer(), nullable=False),
        sa.Column("source_height", sa.Integer(), nullable=False),
        sa.Column("region_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "region_type IN ('detected', 'manual')",
            name=op.f("ck_media_regions_valid_region_type"),
        ),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name=op.f("ck_media_regions_valid_region_confidence"),
        ),
        sa.CheckConstraint(
            "x1 >= 0.0 AND y1 >= 0.0 AND x2 > x1 AND y2 > y1",
            name=op.f("ck_media_regions_valid_pixel_bbox"),
        ),
        sa.CheckConstraint(
            "normalized_x1 >= 0.0 AND normalized_y1 >= 0.0 AND "
            "normalized_x2 <= 1.0 AND normalized_y2 <= 1.0 AND "
            "normalized_x2 > normalized_x1 AND normalized_y2 > normalized_y1",
            name=op.f("ck_media_regions_valid_normalized_bbox"),
        ),
        sa.CheckConstraint("area_pixels > 0.0", name=op.f("ck_media_regions_region_area_positive")),
        sa.CheckConstraint(
            "source_width > 0 AND source_height > 0",
            name=op.f("ck_media_regions_region_source_dims_pos"),
        ),
        sa.ForeignKeyConstraint(
            ["detection_run_id"],
            ["detection_runs.id"],
            name=op.f("fk_media_regions_detection_run_id_detection_runs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["parent_media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_media_regions_parent_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_media_regions")),
    )
    with op.batch_alter_table("media_regions", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_media_regions_class_label"), ["class_label"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_media_regions_detection_run_id"),
            ["detection_run_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_media_regions_fingerprint",
            ["region_fingerprint"],
            unique=False,
        )
        batch_op.create_index(
            "ix_media_regions_parent_label",
            ["parent_media_asset_id", "class_label"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_media_regions_parent_media_asset_id"),
            ["parent_media_asset_id"],
            unique=False,
        )

    op.create_table(
        "region_embeddings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("region_id", sa.String(length=36), nullable=False),
        sa.Column("model_id", sa.String(length=36), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("dtype", sa.String(length=16), nullable=False),
        sa.Column("normalized", sa.Boolean(), nullable=False),
        sa.Column("relative_embedding_path", sa.String(length=512), nullable=False),
        sa.Column("source_sha256_hash", sa.String(length=64), nullable=False),
        sa.Column("embedding_checksum", sa.String(length=64), nullable=False),
        sa.Column("preprocessing_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("crop_padding_ratio", sa.Float(), nullable=False),
        sa.Column("processing_status", sa.String(length=32), nullable=False),
        sa.Column("processing_error", sa.Text(), nullable=True),
        sa.Column("inference_device", sa.String(length=32), nullable=False),
        sa.Column("inference_precision", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "embedding_dimension > 0",
            name=op.f("ck_region_embeddings_region_embedding_dim_positive"),
        ),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name=op.f("ck_region_embeddings_valid_region_embedding_status"),
        ),
        sa.CheckConstraint(
            "inference_precision IN ('fp32', 'fp16')",
            name=op.f("ck_region_embeddings_valid_region_inference_precision"),
        ),
        sa.CheckConstraint(
            "crop_padding_ratio >= 0.0 AND crop_padding_ratio <= 0.5",
            name=op.f("ck_region_embeddings_pad_bounds"),
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["ml_models.id"],
            name=op.f("fk_region_embeddings_model_id_ml_models"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["region_id"],
            ["media_regions.id"],
            name=op.f("fk_region_embeddings_region_id_media_regions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_region_embeddings")),
        sa.UniqueConstraint("region_id", "model_id", name="uq_region_embeddings_region_model"),
        sa.UniqueConstraint(
            "relative_embedding_path",
            name=op.f("uq_region_embeddings_relative_embedding_path"),
        ),
    )
    with op.batch_alter_table("region_embeddings", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_region_embeddings_model_id"), ["model_id"], unique=False
        )
        batch_op.create_index(
            "ix_region_embeddings_model_status",
            ["model_id", "processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_region_embeddings_processing_status"),
            ["processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_region_embeddings_region_id"),
            ["region_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_region_embeddings_source_sha256_hash"),
            ["source_sha256_hash"],
            unique=False,
        )

    # Extend vector_indexes with index_domain ('image' | 'region') preserving existing image rows
    with op.batch_alter_table("vector_indexes", schema=None) as batch_op:
        batch_op.drop_index("ix_uq_vector_indexes_global_scope")
        batch_op.drop_index("ix_uq_vector_indexes_dataset_scope")
        batch_op.add_column(
            sa.Column(
                "index_domain",
                sa.String(length=32),
                nullable=False,
                server_default=sa.text("'image'"),
            )
        )
        batch_op.create_check_constraint(
            "valid_index_domain",
            "index_domain IN ('image', 'region')",
        )
        batch_op.create_index(
            "ix_uq_vector_indexes_global_scope",
            ["model_id", "index_domain", "backend_type"],
            unique=True,
            sqlite_where=sa.text("scope_type = 'global'"),
        )
        batch_op.create_index(
            "ix_uq_vector_indexes_dataset_scope",
            ["model_id", "index_domain", "dataset_id", "backend_type"],
            unique=True,
            sqlite_where=sa.text("scope_type = 'dataset'"),
        )

    # Extend vector_index_entries for XOR image vs region targets preserving autoincrement vector_id
    with op.batch_alter_table(
        "vector_index_entries",
        schema=None,
        recreate="always",
        table_kwargs={"sqlite_autoincrement": True},
    ) as batch_op:
        batch_op.drop_constraint("uq_vector_index_entries_index_embedding", type_="unique")
        batch_op.alter_column(
            "media_embedding_id",
            existing_type=sa.String(length=36),
            nullable=True,
        )
        batch_op.add_column(sa.Column("region_embedding_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("region_id", sa.String(length=36), nullable=True))
        batch_op.create_foreign_key(
            "fk_vector_index_entries_region_embedding_id_region_embeddings",
            "region_embeddings",
            ["region_embedding_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_foreign_key(
            "fk_vector_index_entries_region_id_media_regions",
            "media_regions",
            ["region_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_check_constraint(
            "valid_entry_target_domain",
            "(media_embedding_id IS NOT NULL AND region_embedding_id IS NULL "
            "AND region_id IS NULL) "
            "OR (media_embedding_id IS NULL AND region_embedding_id IS NOT NULL "
            "AND region_id IS NOT NULL)",
        )
        batch_op.create_index(
            batch_op.f("ix_vector_index_entries_region_embedding_id"),
            ["region_embedding_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_vector_index_entries_region_id"),
            ["region_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_uq_vector_index_entries_image_emb",
            ["index_id", "media_embedding_id"],
            unique=True,
            sqlite_where=sa.text("media_embedding_id IS NOT NULL"),
        )
        batch_op.create_index(
            "ix_uq_vector_index_entries_region_emb",
            ["index_id", "region_embedding_id"],
            unique=True,
            sqlite_where=sa.text("region_embedding_id IS NOT NULL"),
        )


def downgrade() -> None:
    op.execute(sa.text("DELETE FROM vector_index_entries WHERE region_embedding_id IS NOT NULL"))
    op.execute(sa.text("DELETE FROM vector_indexes WHERE index_domain = 'region'"))

    with op.batch_alter_table(
        "vector_index_entries",
        schema=None,
        recreate="always",
        table_kwargs={"sqlite_autoincrement": True},
    ) as batch_op:
        batch_op.drop_index("ix_uq_vector_index_entries_region_emb")
        batch_op.drop_index("ix_uq_vector_index_entries_image_emb")
        batch_op.drop_index(batch_op.f("ix_vector_index_entries_region_id"))
        batch_op.drop_index(batch_op.f("ix_vector_index_entries_region_embedding_id"))
        batch_op.drop_constraint(
            op.f("ck_vector_index_entries_valid_entry_target_domain"),
            type_="check",
        )
        batch_op.drop_constraint(
            "fk_vector_index_entries_region_id_media_regions",
            type_="foreignkey",
        )
        batch_op.drop_constraint(
            "fk_vector_index_entries_region_embedding_id_region_embeddings",
            type_="foreignkey",
        )
        batch_op.drop_column("region_id")
        batch_op.drop_column("region_embedding_id")
        batch_op.alter_column(
            "media_embedding_id",
            existing_type=sa.String(length=36),
            nullable=False,
        )
        batch_op.create_unique_constraint(
            "uq_vector_index_entries_index_embedding",
            ["index_id", "media_embedding_id"],
        )

    with op.batch_alter_table("vector_indexes", schema=None) as batch_op:
        batch_op.drop_index("ix_uq_vector_indexes_dataset_scope")
        batch_op.drop_index("ix_uq_vector_indexes_global_scope")
        batch_op.drop_constraint(op.f("ck_vector_indexes_valid_index_domain"), type_="check")
        batch_op.drop_column("index_domain")
        batch_op.create_index(
            "ix_uq_vector_indexes_global_scope",
            ["model_id", "backend_type"],
            unique=True,
            sqlite_where=sa.text("scope_type = 'global'"),
        )
        batch_op.create_index(
            "ix_uq_vector_indexes_dataset_scope",
            ["model_id", "dataset_id", "backend_type"],
            unique=True,
            sqlite_where=sa.text("scope_type = 'dataset'"),
        )

    op.drop_table("region_embeddings")
    op.drop_table("media_regions")
    op.drop_table("detection_runs")
    op.drop_table("detector_models")
