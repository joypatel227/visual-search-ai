"""Phase 10 training runs and versioned adapted model registry tables.

Revision ID: 0007_phase10_model_adaptation
Revises: 0006_phase08_lexical_fts5
Create Date: 2026-12-23 10:50:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_phase10_model_adaptation"
down_revision: str | Sequence[str] | None = "0006_phase08_lexical_fts5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "training_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("run_name", sa.String(length=128), nullable=False),
        sa.Column("adaptation_level", sa.String(length=32), nullable=False),
        sa.Column("adapter_type", sa.String(length=32), nullable=False),
        sa.Column("base_model_id", sa.String(length=36), nullable=True),
        sa.Column("base_model_identifier", sa.String(length=255), nullable=False),
        sa.Column("base_model_revision", sa.String(length=128), nullable=False),
        sa.Column("dataset_id", sa.String(length=128), nullable=False),
        sa.Column("dataset_version", sa.String(length=64), nullable=False),
        sa.Column("dataset_checksum", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("readiness_status", sa.String(length=64), nullable=False),
        sa.Column("trainable_params", sa.Integer(), nullable=False),
        sa.Column("frozen_params", sa.Integer(), nullable=False),
        sa.Column("best_epoch", sa.Integer(), nullable=True),
        sa.Column("best_step", sa.Integer(), nullable=True),
        sa.Column("best_val_metric", sa.Float(), nullable=True),
        sa.Column("best_checkpoint_path", sa.String(length=512), nullable=True),
        sa.Column("checkpoint_checksum", sa.String(length=64), nullable=True),
        sa.Column("config_json", sa.Text(), nullable=False),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("random_seed", sa.Integer(), nullable=False),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "adaptation_level IN ("
            "'baseline_frozen', 'projection', 'lora', 'partial_finetune', 'full_finetune')",
            name=op.f("ck_training_runs_valid_training_adaptation_level"),
        ),
        sa.CheckConstraint(
            "adapter_type IN ('identity', 'linear', 'residual', 'mlp', 'lora', 'full')",
            name=op.f("ck_training_runs_valid_training_adapter_type"),
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'interrupted', 'blocked', 'failed')",
            name=op.f("ck_training_runs_valid_training_run_status"),
        ),
        sa.CheckConstraint(
            "trainable_params >= 0",
            name=op.f("ck_training_runs_trainable_params_non_negative"),
        ),
        sa.CheckConstraint(
            "frozen_params >= 0",
            name=op.f("ck_training_runs_frozen_params_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["base_model_id"],
            ["ml_models.id"],
            name=op.f("fk_training_runs_base_model_id_ml_models"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_training_runs")),
    )
    with op.batch_alter_table("training_runs", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_training_runs_adaptation_level"), ["adaptation_level"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_training_runs_base_model_id"), ["base_model_id"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_training_runs_dataset_checksum"), ["dataset_checksum"], unique=False
        )
        batch_op.create_index(batch_op.f("ix_training_runs_run_name"), ["run_name"], unique=False)
        batch_op.create_index(batch_op.f("ix_training_runs_status"), ["status"], unique=False)

    op.create_table(
        "adapted_model_versions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("ml_model_id", sa.String(length=36), nullable=False),
        sa.Column("parent_ml_model_id", sa.String(length=36), nullable=True),
        sa.Column("training_run_id", sa.String(length=36), nullable=True),
        sa.Column("adaptation_level", sa.String(length=32), nullable=False),
        sa.Column("adapter_type", sa.String(length=32), nullable=False),
        sa.Column("lifecycle_status", sa.String(length=32), nullable=False),
        sa.Column("adapter_checksum", sa.String(length=64), nullable=False),
        sa.Column("checkpoint_relative_path", sa.String(length=512), nullable=False),
        sa.Column("dataset_version", sa.String(length=64), nullable=False),
        sa.Column("validation_metrics_json", sa.Text(), nullable=False),
        sa.Column("resource_requirements_json", sa.Text(), nullable=False),
        sa.Column("is_active_promoted", sa.Boolean(), nullable=False),
        sa.Column("promoted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "adaptation_level IN ("
            "'baseline_frozen', 'projection', 'lora', 'partial_finetune', 'full_finetune')",
            name=op.f("ck_adapted_model_versions_valid_adapted_model_level"),
        ),
        sa.CheckConstraint(
            "adapter_type IN ('identity', 'linear', 'residual', 'mlp', 'lora', 'full')",
            name=op.f("ck_adapted_model_versions_valid_adapted_model_type"),
        ),
        sa.CheckConstraint(
            "lifecycle_status IN ("
            "'experimental', 'validated', 'promoted', 'rejected', 'rolled_back')",
            name=op.f("ck_adapted_model_versions_valid_adapted_lifecycle_status"),
        ),
        sa.ForeignKeyConstraint(
            ["ml_model_id"],
            ["ml_models.id"],
            name=op.f("fk_adapted_model_versions_ml_model_id_ml_models"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["parent_ml_model_id"],
            ["ml_models.id"],
            name=op.f("fk_adapted_model_versions_parent_ml_model_id_ml_models"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["training_run_id"],
            ["training_runs.id"],
            name=op.f("fk_adapted_model_versions_training_run_id_training_runs"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_adapted_model_versions")),
        sa.UniqueConstraint("ml_model_id", name=op.f("uq_adapted_model_versions_ml_model_id")),
    )
    with op.batch_alter_table("adapted_model_versions", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_adapted_model_versions_adapter_checksum"),
            ["adapter_checksum"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_adapted_model_versions_lifecycle_status"),
            ["lifecycle_status"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_adapted_model_versions_ml_model_id"),
            ["ml_model_id"],
            unique=True,
        )
        batch_op.create_index(
            batch_op.f("ix_adapted_model_versions_parent_ml_model_id"),
            ["parent_ml_model_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_adapted_model_versions_training_run_id"),
            ["training_run_id"],
            unique=False,
        )
    op.create_index(
        "ix_uq_adapted_model_versions_single_promoted",
        "adapted_model_versions",
        ["is_active_promoted"],
        unique=True,
        sqlite_where=sa.text("is_active_promoted = 1"),
    )


def downgrade() -> None:
    op.drop_index(
        "ix_uq_adapted_model_versions_single_promoted", table_name="adapted_model_versions"
    )
    op.drop_table("adapted_model_versions")
    op.drop_table("training_runs")
