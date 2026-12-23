"""Shared ORM-to-schema serializer helpers for local processing jobs."""

from __future__ import annotations

import json

from backend.app.database.models import ProcessingJob
from backend.app.schemas.datasets import ProcessingJobOut


def serialize_job(job: ProcessingJob) -> ProcessingJobOut:
    """Convert ORM ProcessingJob into API schema without circular router imports."""
    errors: list[str] = []
    if job.error_summary:
        try:
            parsed = json.loads(job.error_summary)
            if isinstance(parsed, list):
                errors = [str(item) for item in parsed]
        except json.JSONDecodeError:
            errors = [job.error_summary]

    summary_dict: dict[str, object] = {}
    raw_res = getattr(job, "result_summary_json", None)
    if raw_res:
        try:
            parsed_res = json.loads(raw_res)
            if isinstance(parsed_res, dict):
                summary_dict = parsed_res
        except json.JSONDecodeError:
            summary_dict = {}

    return ProcessingJobOut(
        id=job.id,
        job_type=job.job_type,
        status=job.status,
        media_asset_id=getattr(job, "media_asset_id", None),
        dataset_id=getattr(job, "dataset_id", None),
        parent_job_id=getattr(job, "parent_job_id", None),
        current_stage=getattr(job, "current_stage", None),
        progress_percent=float(getattr(job, "progress_percent", 0.0) or 0.0),
        total_items=job.total_items,
        processed_items=job.processed_items,
        successful_items=job.successful_items,
        failed_items=job.failed_items,
        skipped_items=job.skipped_items,
        error_summary=errors,
        result_summary=summary_dict,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        cancel_requested_at=getattr(job, "cancel_requested_at", None),
        interrupted_at=getattr(job, "interrupted_at", None),
        updated_at=getattr(job, "updated_at", None),
    )
