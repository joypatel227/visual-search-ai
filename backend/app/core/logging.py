"""Structured JSON logging configuration and request correlation context."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

_MANAGED_HANDLER_ATTR = "_vsa_managed_handler"


def get_request_id() -> str:
    """Return the active request ID from context, or '-' outside a request."""
    return request_id_ctx.get()


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON objects."""

    def __init__(self, app_name: str = "visual-search-ai") -> None:
        super().__init__()
        self.app_name = app_name

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "service": self.app_name,
            "logger": record.name,
            "request_id": getattr(record, "request_id", get_request_id()),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def shutdown_logging() -> None:
    """Flush and close all application-managed logging handlers safely."""
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        if getattr(handler, _MANAGED_HANDLER_ATTR, False):
            root_logger.removeHandler(handler)
            try:
                handler.flush()
            finally:
                handler.close()


def configure_logging(
    *,
    log_level: str = "INFO",
    logs_dir: Path | None = None,
    app_name: str = "visual-search-ai",
) -> logging.Logger:
    """Configure structured JSON console and optional rotating file logging."""
    shutdown_logging()

    level = getattr(logging, log_level.upper(), logging.INFO)
    formatter = JsonLogFormatter(app_name=app_name)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    setattr(console_handler, _MANAGED_HANDLER_ATTR, True)
    root_logger.addHandler(console_handler)

    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            logs_dir / "backend.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        setattr(file_handler, _MANAGED_HANDLER_ATTR, True)
        root_logger.addHandler(file_handler)

    for noisy_logger in ("uvicorn.access",):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return logging.getLogger(app_name)
