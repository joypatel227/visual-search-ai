"""ASGI request correlation ID and structured HTTP access logging middleware."""

from __future__ import annotations

import logging
import re
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.app.core.logging import request_id_ctx

logger = logging.getLogger("backend.http")
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _extract_or_generate_request_id(headers: list[tuple[bytes, bytes]]) -> str:
    for raw_key, raw_value in headers:
        if raw_key.lower() == b"x-request-id":
            candidate = raw_value.decode("ascii", errors="ignore").strip()
            if _VALID_REQUEST_ID.fullmatch(candidate):
                return candidate
    return uuid.uuid4().hex


class RequestIDMiddleware:
    """Attach a unique request ID to request state, logs, and response headers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _extract_or_generate_request_id(scope.get("headers", []))
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_ctx.set(request_id)

        method = scope.get("method", "UNKNOWN")
        path = scope.get("path", "")
        started_at = time.perf_counter()
        status_code = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 500))
                headers = list(message.get("headers", []))
                headers = [(k, v) for k, v in headers if k.lower() != b"x-request-id"]
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            logger.info("%s %s -> %s (%.2f ms)", method, path, status_code, duration_ms)
            request_id_ctx.reset(token)
