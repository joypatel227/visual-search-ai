"""ASGI request correlation ID and structured HTTP access logging middleware."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import UTC, datetime

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.app.core.logging import request_id_ctx

logger = logging.getLogger("backend.http")
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestSizeLimitMiddleware:
    """Reject oversized non-multipart HTTP bodies early with uniform 413 JSON responses."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int = 2_097_152) -> None:
        self.app = app
        self.max_body_bytes = int(max_body_bytes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        ctype = headers.get(b"content-type", "").lower()
        # Multipart uploads enforce dedicated image/video size caps cleanly via streaming.
        if ctype.startswith("multipart/form-data"):
            await self.app(scope, receive, send)
            return

        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                if int(raw_cl) > self.max_body_bytes:
                    await self._send_413(scope, send)
                    return
            except ValueError:
                pass

        received = 0

        async def bounded_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise _BodyTooLargeError()
            return message

        try:
            await self.app(scope, bounded_receive, send)
        except _BodyTooLargeError:
            await self._send_413(scope, send)

    async def _send_413(self, scope: Scope, send: Send) -> None:
        req_id = str(scope.get("state", {}).get("request_id") or uuid.uuid4().hex)
        payload = json.dumps(
            {
                "success": False,
                "request_id": req_id,
                "timestamp": datetime.now(UTC).isoformat(),
                "error": {
                    "code": "payload_too_large",
                    "message": (f"Request body exceeds limit of {self.max_body_bytes} bytes."),
                    "details": {"max_json_request_bytes": self.max_body_bytes},
                },
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode("ascii")),
                    (b"x-request-id", req_id.encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})


class _BodyTooLargeError(Exception):
    pass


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
