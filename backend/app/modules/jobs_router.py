"""Versioned processing job status inspection endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.app.core.exceptions import NotFoundError
from backend.app.core.logging import get_request_id
from backend.app.database.session import get_db_session
from backend.app.modules.jobs.serializers import serialize_job
from backend.app.modules.media.repository import MediaRepository
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.datasets import ProcessingJobOut

router = APIRouter(prefix="/v1/processing", tags=["Processing"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


@router.get(
    "/jobs/{job_id}",
    response_model=SuccessResponse[ProcessingJobOut],
    summary="Inspect processing job status and counters",
)
def get_processing_job(
    job_id: str,
    request: Request,
    session: Session = Depends(get_db_session),
) -> SuccessResponse[ProcessingJobOut]:
    """Return status, item counters, and summarized errors for a processing job."""
    repo = MediaRepository(session)
    job = repo.get_job_by_id(job_id)
    if job is None:
        raise NotFoundError("Processing job not found.")
    return SuccessResponse(
        request_id=_request_id(request),
        data=serialize_job(job),
    )
