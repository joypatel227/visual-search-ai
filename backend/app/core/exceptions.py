"""Centralized custom exceptions and FastAPI exception handlers."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.core.logging import get_request_id

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base application exception mapped to a structured JSON error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "internal_error",
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details


class ConfigurationError(AppError):
    """Raised when application settings or environment values are invalid."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="configuration_error",
            details=details,
        )


class StorageError(AppError):
    """Raised when local storage validation or directory initialization fails."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="storage_error",
            details=details,
        )


class DatabaseError(AppError):
    """Raised when SQLite initialization or connectivity verification fails."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="database_error",
            details=details,
        )


class ServiceUnavailableError(AppError):
    """Raised when a readiness check determines the local service is not ready."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="service_unavailable",
            details=details,
        )


class ResourceExhaustedError(AppError):
    """Raised when local queues, memory, or execution limits refuse additional work."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="resource_exhausted",
            details=details,
        )


class NotFoundError(AppError):
    """Raised when a requested resource does not exist."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="not_found",
            details=details,
        )


class ConflictError(AppError):
    """Raised on resource conflicts such as duplicate names or shared deletions."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "conflict",
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_409_CONFLICT,
            error_code=error_code,
            details=details,
        )


class ValidationAppError(AppError):
    """Raised when domain or media validation fails."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "validation_error",
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code=error_code,
            details=details,
        )


class PayloadTooLargeError(AppError):
    """Raised when an uploaded file exceeds configured byte limits."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            error_code="payload_too_large",
            details=details,
        )


class UnsupportedMediaTypeError(AppError):
    """Raised when a file extension, MIME type, or format is unsupported."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            error_code="unsupported_media_type",
            details=details,
        )


class ModelArtifactMissingError(AppError):
    """Raised when required local model weights or configs are missing offline."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="model_artifacts_missing",
            details=details,
        )


class InferenceExecutionError(AppError):
    """Raised when model inference fails or exhausts compute resources."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "inference_error",
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )


class VectorBackendUnavailableError(AppError):
    """Raised when a requested vector search backend (e.g. FAISS) is unavailable."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="vector_backend_unavailable",
            details=details,
        )


class IndexNotReadyError(AppError):
    """Raised when a vector index is unbuilt, failed, or otherwise unavailable for search."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_409_CONFLICT,
            error_code="index_not_ready",
            details=details,
        )


class IndexCorruptionError(AppError):
    """Raised when serialized vector index artifacts fail checksum or structural checks."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="index_corrupted",
            details=details,
        )


def _resolve_request_id(request: Request) -> str:
    state_id = getattr(request.state, "request_id", None)
    if isinstance(state_id, str) and state_id:
        return state_id
    return get_request_id()


def _error_payload(
    *,
    request: Request,
    error_code: str,
    message: str,
    details: Any = None,
) -> dict[str, Any]:
    return {
        "success": False,
        "request_id": _resolve_request_id(request),
        "timestamp": datetime.now(UTC).isoformat(),
        "error": {
            "code": error_code,
            "message": message,
            "details": details,
        },
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Register uniform structured JSON exception handlers on the FastAPI app."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        logger.warning(
            "Application error [%s]: %s",
            exc.error_code,
            exc.message,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                request=request,
                error_code=exc.error_code,
                message=exc.message,
                details=exc.details,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "HTTP request error."
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(
                request=request,
                error_code=f"http_{exc.status_code}",
                message=message,
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized = [
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(
                request=request,
                error_code="validation_error",
                message="Request validation failed.",
                details=sanitized,
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception during request processing: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                request=request,
                error_code="internal_server_error",
                message="An unexpected internal error occurred.",
            ),
        )
