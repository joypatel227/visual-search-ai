"""Health check endpoints for local liveness and readiness verification."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.core.config import Settings
from backend.app.core.exceptions import DatabaseError, ServiceUnavailableError
from backend.app.core.logging import get_request_id
from backend.app.core.storage import StoragePaths
from backend.app.database.session import DatabaseManager
from backend.app.schemas.common import SuccessResponse
from backend.app.schemas.system import LivenessData, ReadinessChecks, ReadinessData

router = APIRouter(prefix="/health", tags=["Health"])


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or get_request_id())


@router.get(
    "/live",
    response_model=SuccessResponse[LivenessData],
    summary="Process liveness probe",
)
def liveness_probe(request: Request) -> SuccessResponse[LivenessData]:
    """Verify that the FastAPI process is alive and responding to HTTP requests."""
    settings: Settings = request.app.state.settings
    return SuccessResponse(
        request_id=_request_id(request),
        data=LivenessData(
            status="alive",
            app_name=settings.app_name,
            app_version=settings.app_version,
            environment=settings.environment,
        ),
    )


@router.get(
    "/ready",
    response_model=SuccessResponse[ReadinessData],
    summary="Local service readiness probe",
)
def readiness_probe(request: Request) -> SuccessResponse[ReadinessData]:
    """Verify local storage directories and SQLite database connectivity."""
    storage_paths: StoragePaths | None = getattr(request.app.state, "storage_paths", None)
    db: DatabaseManager | None = getattr(request.app.state, "db", None)

    storage_ok = bool(storage_paths is not None and storage_paths.all_directories_exist())
    db_ok = False
    fk_enabled = False

    if db is not None:
        try:
            status_info = db.verify_connectivity()
            db_ok = status_info.connected and status_info.foreign_keys_enabled
            fk_enabled = status_info.foreign_keys_enabled
        except DatabaseError:
            db_ok = False

    checks = ReadinessChecks(
        storage="ok" if storage_ok else "error",
        database="ok" if db_ok else "error",
        foreign_keys_enabled=fk_enabled,
    )

    if not (storage_ok and db_ok):
        raise ServiceUnavailableError(
            "Local service dependencies are not ready.",
            details=checks.model_dump(),
        )

    return SuccessResponse(
        request_id=_request_id(request),
        data=ReadinessData(status="ready", checks=checks),
    )
