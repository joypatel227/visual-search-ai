"""Phase 03 model registry and media embedding metadata tables.

Revision ID: 0002_phase03_models_and_embeddings
Revises: 0001_phase02_media_domain
Create Date: 2026-12-22 15:50:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_phase03_models_and_embeddings"
down_revision: str | Sequence[str] | None = "0001_phase02_media_domain"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "ml_models",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("model_identifier", sa.String(length=255), nullable=False),
        sa.Column("model_revision", sa.String(length=128), nullable=False),
        sa.Column("architecture", sa.String(length=128), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("model_artifact_reference", sa.String(length=512), nullable=False),
        sa.Column("model_configuration", sa.Text(), nullable=False),
        sa.Column("preprocessing_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("tokenizer_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "embedding_dimension > 0",
            name=op.f("ck_ml_models_embedding_dimension_positive"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ml_models")),
        sa.UniqueConstraint(
            "provider",
            "model_identifier",
            "model_revision",
            "preprocessing_fingerprint",
            "tokenizer_fingerprint",
            name="uq_ml_models_identity",
        ),
    )
    with op.batch_alter_table("ml_models", schema=None) as batch_op:
        batch_op.create_index(
            "ix_ml_models_identifier_revision",
            ["model_identifier", "model_revision"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_ml_models_model_identifier"),
            ["model_identifier"],
            unique=False,
        )

    op.create_table(
        "media_embeddings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("model_id", sa.String(length=36), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("dtype", sa.String(length=16), nullable=False),
        sa.Column("normalized", sa.Boolean(), nullable=False),
        sa.Column("relative_embedding_path", sa.String(length=512), nullable=False),
        sa.Column("source_sha256_hash", sa.String(length=64), nullable=False),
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
            name=op.f("ck_media_embeddings_embedding_dim_positive"),
        ),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'processing', 'ready', 'failed')",
            name=op.f("ck_media_embeddings_valid_embedding_status"),
        ),
        sa.CheckConstraint(
            "inference_precision IN ('fp32', 'fp16')",
            name=op.f("ck_media_embeddings_valid_inference_precision"),
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_media_embeddings_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["ml_models.id"],
            name=op.f("fk_media_embeddings_model_id_ml_models"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_media_embeddings")),
        sa.UniqueConstraint(
            "media_asset_id",
            "model_id",
            name="uq_media_embeddings_asset_model",
        ),
        sa.UniqueConstraint(
            "relative_embedding_path",
            name=op.f("uq_media_embeddings_relative_embedding_path"),
        ),
    )
    with op.batch_alter_table("media_embeddings", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_media_embeddings_media_asset_id"),
            ["media_asset_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_media_embeddings_model_id"),
            ["model_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_media_embeddings_model_status",
            ["model_id", "processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_media_embeddings_processing_status"),
            ["processing_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_media_embeddings_source_sha256_hash"),
            ["source_sha256_hash"],
            unique=False,
        )


def downgrade() -> None:
    op.drop_table("media_embeddings")
    op.drop_table("ml_models")
