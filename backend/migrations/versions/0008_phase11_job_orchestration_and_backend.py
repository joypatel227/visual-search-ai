"""Phase 11 durable local processing job orchestration and backend state extensions.

Revision ID: 0008_phase11_job_orchestration
Revises: 0007_phase10_model_adaptation
Create Date: 2026-12-23 11:30:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008_phase11_job_orchestration"
down_revision: str | Sequence[str] | None = "0007_phase10_model_adaptation"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OLD_STATUS_CHECK = (
    "status IN ('pending', 'running', 'completed', 'completed_with_errors', 'failed')"
)
_NEW_STATUS_CHECK = (
    "status IN ('pending', 'queued', 'running', 'cancel_requested', "
    "'cancelled', 'interrupted', 'completed', 'completed_with_errors', 'failed')"
)


def upgrade() -> None:
    with op.batch_alter_table("processing_jobs", schema=None) as batch_op:
        batch_op.drop_constraint(
            op.f("ck_processing_jobs_valid_job_status"),
            type_="check",
        )
        batch_op.add_column(sa.Column("media_asset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("dataset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("parent_job_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("current_stage", sa.String(length=128), nullable=True))
        batch_op.add_column(
            sa.Column(
                "progress_percent",
                sa.Float(),
                nullable=False,
                server_default="0.0",
            )
        )
        batch_op.add_column(sa.Column("request_fingerprint", sa.String(length=64), nullable=True))
        batch_op.add_column(
            sa.Column(
                "payload_json",
                sa.Text(),
                nullable=False,
                server_default="{}",
            )
        )
        batch_op.add_column(
            sa.Column(
                "result_summary_json",
                sa.Text(),
                nullable=False,
                server_default="{}",
            )
        )
        batch_op.add_column(
            sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(sa.Column("interrupted_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True))

        batch_op.create_check_constraint(
            op.f("ck_processing_jobs_valid_job_status"),
            _NEW_STATUS_CHECK,
        )
        batch_op.create_check_constraint(
            op.f("ck_processing_jobs_progress_percent_bounds"),
            "progress_percent >= 0.0 AND progress_percent <= 100.0",
        )
        batch_op.create_foreign_key(
            op.f("fk_processing_jobs_media_asset_id_media_assets"),
            "media_assets",
            ["media_asset_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_foreign_key(
            op.f("fk_processing_jobs_dataset_id_datasets"),
            "datasets",
            ["dataset_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_foreign_key(
            op.f("fk_processing_jobs_parent_job_id_processing_jobs"),
            "processing_jobs",
            ["parent_job_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index(
            batch_op.f("ix_processing_jobs_media_asset_id"),
            ["media_asset_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_processing_jobs_dataset_id"),
            ["dataset_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_processing_jobs_request_fingerprint"),
            ["request_fingerprint"],
            unique=False,
        )


def downgrade() -> None:
    # Normalize extended job statuses back into original allowed set before restoring constraint.
    op.execute(
        sa.text(
            "UPDATE processing_jobs SET status = 'failed' WHERE status NOT IN "
            "('pending', 'running', 'completed', 'completed_with_errors', 'failed')"
        )
    )
    with op.batch_alter_table("processing_jobs", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_processing_jobs_request_fingerprint"))
        batch_op.drop_index(batch_op.f("ix_processing_jobs_dataset_id"))
        batch_op.drop_index(batch_op.f("ix_processing_jobs_media_asset_id"))
        batch_op.drop_constraint(
            op.f("fk_processing_jobs_parent_job_id_processing_jobs"),
            type_="foreignkey",
        )
        batch_op.drop_constraint(
            op.f("fk_processing_jobs_dataset_id_datasets"),
            type_="foreignkey",
        )
        batch_op.drop_constraint(
            op.f("fk_processing_jobs_media_asset_id_media_assets"),
            type_="foreignkey",
        )
        batch_op.drop_constraint(
            op.f("ck_processing_jobs_progress_percent_bounds"),
            type_="check",
        )
        batch_op.drop_constraint(
            op.f("ck_processing_jobs_valid_job_status"),
            type_="check",
        )
        batch_op.drop_column("updated_at")
        batch_op.drop_column("interrupted_at")
        batch_op.drop_column("cancel_requested_at")
        batch_op.drop_column("result_summary_json")
        batch_op.drop_column("payload_json")
        batch_op.drop_column("request_fingerprint")
        batch_op.drop_column("progress_percent")
        batch_op.drop_column("current_stage")
        batch_op.drop_column("parent_job_id")
        batch_op.drop_column("dataset_id")
        batch_op.drop_column("media_asset_id")
        batch_op.create_check_constraint(
            op.f("ck_processing_jobs_valid_job_status"),
            _OLD_STATUS_CHECK,
        )
