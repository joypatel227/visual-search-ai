"""Local persistent job management endpoints (`/v1/jobs/*`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from backend.app.core.logging import get_request_id
from backend.app.database.session import get_db_session
from backend.app.modules.jobs.manager import LocalJobManager
from backend.app.modules.jobs.serializers import serialize_job
from backend.app.modules.media.repository import MediaRepository
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.datasets import PaginatedJobsData, ProcessingJobOut

router = APIRouter(prefix="/v1/jobs", tags=["Jobs"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


def _job_manager(request: Request) -> LocalJobManager:
    return request.app.state.job_manager


@router.get(
    "",
    response_model=SuccessResponse[PaginatedJobsData],
    summary="List local processing jobs with filters and pagination",
)
def list_jobs(
    request: Request,
    status: str | None = Query(default=None),
    job_type: str | None = Query(default=None),
    media_asset_id: str | None = Query(default=None),
    dataset_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_db_session),
) -> SuccessResponse[PaginatedJobsData]:
    """List persisted jobs ordered newest-first with queue concurrency metadata."""
    repo = MediaRepository(session)
    items, total, active_cnt = repo.list_jobs_paginated(
        status=status,
        job_type=job_type,
        media_asset_id=media_asset_id,
        dataset_id=dataset_id,
        limit=limit,
        offset=offset,
    )
    settings = request.app.state.settings
    return SuccessResponse(
        request_id=_request_id(request),
        data=PaginatedJobsData(
            items=[serialize_job(item) for item in items],
            total=total,
            limit=limit,
            offset=offset,
            worker_max_concurrency=settings.job_max_workers,
            active_job_count=active_cnt,
        ),
    )


@router.get(
    "/{job_id}",
    response_model=SuccessResponse[ProcessingJobOut],
    summary="Inspect single job progress, current stage, counters, and errors",
)
def get_job(
    job_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[ProcessingJobOut]:
    """Retrieve full status and progress metrics for a persisted job."""
    repo = MediaRepository(session)
    job = repo.get_job_by_id(job_id)
    if job is None:
        from backend.app.core.exceptions import NotFoundError

        raise NotFoundError("Processing job not found.")
    return SuccessResponse(
        request_id=_request_id(request),
        data=serialize_job(job),
    )


@router.post(
    "/{job_id}/cancel",
    response_model=SuccessResponse[ProcessingJobOut],
    summary="Cancel a queued job or request cooperative cancellation for a running job",
)
def cancel_job(
    job_id: str,
    request: Request,
) -> SuccessResponse[ProcessingJobOut]:
    """Cancel a queued job immediately or mark running jobs for stage-boundary stop."""
    mgr = _job_manager(request)
    job = mgr.cancel_job(job_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=serialize_job(job),
    )


@router.post(
    "/{job_id}/retry",
    response_model=SuccessResponse[ProcessingJobOut],
    summary="Retry a failed, cancelled, interrupted, or partially completed job",
)
def retry_job(
    job_id: str,
    request: Request,
) -> SuccessResponse[ProcessingJobOut]:
    """Create a linked child retry job from the persisted original job payload."""
    mgr = _job_manager(request)
    job = mgr.retry_job(job_id)
    return SuccessResponse(
        request_id=_request_id(request),
        data=serialize_job(job),
    )
