"""Phase 08 sparse lexical documents, index state, and SQLite FTS5 virtual table.

Revision ID: 0006_phase08_lexical_fts5
Revises: 0005_phase07_video_search
Create Date: 2026-12-22 23:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006_phase08_lexical_fts5"
down_revision: str | Sequence[str] | None = "0005_phase07_video_search"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "lexical_documents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("media_asset_id", sa.String(length=36), nullable=False),
        sa.Column("media_type", sa.String(length=32), nullable=False),
        sa.Column("original_filename", sa.Text(), nullable=False),
        sa.Column("captions_text", sa.Text(), nullable=False),
        sa.Column("detector_labels_text", sa.Text(), nullable=False),
        sa.Column("dataset_names_text", sa.Text(), nullable=False),
        sa.Column("video_metadata_text", sa.Text(), nullable=False),
        sa.Column("user_descriptions_text", sa.Text(), nullable=False),
        sa.Column("field_provenance_json", sa.Text(), nullable=False),
        sa.Column("document_checksum", sa.String(length=64), nullable=False),
        sa.Column("fts_rowid", sa.Integer(), nullable=True),
        sa.Column("sync_status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "media_type IN ('image', 'video')",
            name=op.f("ck_lexical_documents_valid_lexical_media_type"),
        ),
        sa.CheckConstraint(
            "sync_status IN ('synced', 'stale')",
            name=op.f("ck_lexical_documents_valid_lexical_sync_status"),
        ),
        sa.ForeignKeyConstraint(
            ["media_asset_id"],
            ["media_assets.id"],
            name=op.f("fk_lexical_documents_media_asset_id_media_assets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_lexical_documents")),
        sa.UniqueConstraint(
            "media_asset_id",
            name=op.f("uq_lexical_documents_media_asset_id"),
        ),
    )
    with op.batch_alter_table("lexical_documents", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_lexical_documents_document_checksum"),
            ["document_checksum"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_lexical_documents_fts_rowid"),
            ["fts_rowid"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_lexical_documents_media_asset_id"),
            ["media_asset_id"],
            unique=True,
        )

    op.create_table(
        "lexical_index_state",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("backend_type", sa.String(length=32), nullable=False),
        sa.Column("tokenizer_name", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("total_documents", sa.Integer(), nullable=False),
        sa.Column("index_checksum", sa.String(length=64), nullable=True),
        sa.Column("field_weights_json", sa.Text(), nullable=False),
        sa.Column("last_rebuilt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "backend_type IN ('sqlite_fts5', 'python_bm25_fallback')",
            name=op.f("ck_lexical_index_state_valid_lexical_backend_type"),
        ),
        sa.CheckConstraint(
            "status IN ('unbuilt', 'ready', 'stale', 'corrupted')",
            name=op.f("ck_lexical_index_state_valid_lexical_index_status"),
        ),
        sa.CheckConstraint(
            "total_documents >= 0",
            name=op.f("ck_lexical_index_state_lexical_total_docs_non_negative"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_lexical_index_state")),
    )

    conn = op.get_bind()
    fts5_enabled = bool(
        conn.execute(sa.text("SELECT sqlite_compileoption_used('ENABLE_FTS5')")).scalar()
    )
    if fts5_enabled:
        op.execute(
            sa.text(
                "CREATE VIRTUAL TABLE IF NOT EXISTS media_lexical_fts USING fts5("
                "media_asset_id UNINDEXED, "
                "original_filename, "
                "captions_text, "
                "detector_labels_text, "
                "dataset_names_text, "
                "video_metadata_text, "
                "user_descriptions_text, "
                "tokenize='unicode61 remove_diacritics 2'"
                ")"
            )
        )
        op.execute(
            sa.text(
                "CREATE TRIGGER IF NOT EXISTS tr_lexical_documents_after_delete "
                "AFTER DELETE ON lexical_documents "
                "WHEN old.fts_rowid IS NOT NULL "
                "BEGIN "
                "DELETE FROM media_lexical_fts WHERE rowid = old.fts_rowid; "
                "END"
            )
        )


def downgrade() -> None:
    op.execute(sa.text("DROP TRIGGER IF EXISTS tr_lexical_documents_after_delete"))
    op.execute(sa.text("DROP TABLE IF EXISTS media_lexical_fts"))
    op.drop_table("lexical_index_state")
    op.drop_table("lexical_documents")
