"""Phase 04 vector_indexes and vector_index_entries tables.

Revision ID: 0003_phase04_vector_indexes
Revises: 0002_phase03_models_and_embeddings
Create Date: 2026-12-22 16:40:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_phase04_vector_indexes"
down_revision: str | Sequence[str] | None = "0002_phase03_models_and_embeddings"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "vector_indexes",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("model_id", sa.String(length=36), nullable=False),
        sa.Column("index_name", sa.String(length=255), nullable=False),
        sa.Column("scope_type", sa.String(length=32), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=True),
        sa.Column("backend_type", sa.String(length=32), nullable=False),
        sa.Column("index_type", sa.String(length=64), nullable=False),
        sa.Column("similarity_metric", sa.String(length=32), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("index_version", sa.Integer(), nullable=False),
        sa.Column("active_generation", sa.String(length=64), nullable=True),
        sa.Column("vector_count", sa.Integer(), nullable=False),
        sa.Column("relative_index_path", sa.String(length=512), nullable=True),
        sa.Column("index_checksum", sa.String(length=64), nullable=True),
        sa.Column("manifest_checksum", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_built_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "scope_type IN ('global', 'dataset')",
            name=op.f("ck_vector_indexes_valid_scope_type"),
        ),
        sa.CheckConstraint(
            "(scope_type = 'global' AND dataset_id IS NULL) OR "
            "(scope_type = 'dataset' AND dataset_id IS NOT NULL)",
            name=op.f("ck_vector_indexes_valid_scope_dataset_binding"),
        ),
        sa.CheckConstraint(
            "backend_type IN ('faiss', 'numpy')",
            name=op.f("ck_vector_indexes_valid_backend_type"),
        ),
        sa.CheckConstraint(
            "status IN ('unbuilt', 'building', 'ready', 'stale', 'failed', 'corrupted')",
            name=op.f("ck_vector_indexes_valid_index_status"),
        ),
        sa.CheckConstraint(
            "embedding_dimension > 0",
            name=op.f("ck_vector_indexes_index_dim_positive"),
        ),
        sa.CheckConstraint(
            "index_version >= 1",
            name=op.f("ck_vector_indexes_index_version_positive"),
        ),
        sa.CheckConstraint(
            "vector_count >= 0",
            name=op.f("ck_vector_indexes_vector_count_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["datasets.id"],
            name=op.f("fk_vector_indexes_dataset_id_datasets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["ml_models.id"],
            name=op.f("fk_vector_indexes_model_id_ml_models"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_vector_indexes")),
        sa.UniqueConstraint("index_name", name=op.f("uq_vector_indexes_index_name")),
    )
    with op.batch_alter_table("vector_indexes", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_vector_indexes_dataset_id"),
            ["dataset_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_vector_indexes_index_name"),
            ["index_name"],
            unique=True,
        )
        batch_op.create_index(
            batch_op.f("ix_vector_indexes_model_id"),
            ["model_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_vector_indexes_status"),
            ["status"],
            unique=False,
        )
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

    op.create_table(
        "vector_index_entries",
        sa.Column("vector_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("index_id", sa.String(length=36), nullable=False),
        sa.Column("media_embedding_id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("embedding_checksum", sa.String(length=64), nullable=False),
        sa.Column("sync_state", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "sync_state IN ('synced', 'pending', 'stale', 'removed')",
            name=op.f("ck_vector_index_entries_valid_entry_sync_state"),
        ),
        sa.ForeignKeyConstraint(
            ["index_id"],
            ["vector_indexes.id"],
            name=op.f("fk_vector_index_entries_index_id_vector_indexes"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_vector_index_entries_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["media_embedding_id"],
            ["media_embeddings.id"],
            name=op.f("fk_vector_index_entries_media_embedding_id_media_embeddings"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("vector_id", name=op.f("pk_vector_index_entries")),
        sa.UniqueConstraint(
            "index_id",
            "media_embedding_id",
            name="uq_vector_index_entries_index_embedding",
        ),
        sqlite_autoincrement=True,
    )
    with op.batch_alter_table("vector_index_entries", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_vector_index_entries_index_id"),
            ["index_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_vector_index_entries_index_sync",
            ["index_id", "sync_state"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_vector_index_entries_media_asset_id"),
            ["media_asset_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_vector_index_entries_media_embedding_id"),
            ["media_embedding_id"],
            unique=False,
        )


def downgrade() -> None:
    op.drop_table("vector_index_entries")
    op.drop_table("vector_indexes")
