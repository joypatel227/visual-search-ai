"""Shared structured API response and error envelope schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class SuccessResponse(BaseModel, Generic[T]):
    """Standard success envelope returned by all API endpoints."""

    success: bool = True
    request_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    data: T


class ErrorDetail(BaseModel):
    """Structured error body without internal host path or traceback exposure."""

    code: str
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Standard error envelope returned by exception handlers."""

    success: bool = False
    request_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    error: ErrorDetail
