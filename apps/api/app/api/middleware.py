"""ASGI Observability middleware: Request correlation IDs and structured logging."""

from contextvars import ContextVar
import logging
import re
import time
from typing import Callable
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger(__name__)

# Context variable preserving the active request ID across async task boundaries
request_id_ctx_var: ContextVar[str] = ContextVar("request_id", default="-")

# Sanitization regex for client-supplied correlation IDs (alphanumeric, hyphens, underscores, dots; 1-64 chars)
_SAFE_REQUEST_ID_REGEX = re.compile(r"^[a-zA-Z0-9_\-\.]{1,64}$")


def get_current_request_id() -> str:
    """Return the active request correlation ID or '-' if outside a request context."""
    return request_id_ctx_var.get()


class RequestIDFilter(logging.Filter):
    """Logging filter that injects the current correlation ID into every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id") or getattr(record, "request_id", None) in (None, "-"):
            record.request_id = get_current_request_id()
        return True


class RequestIDMiddleware(BaseHTTPMiddleware):
    """ASGI Middleware managing X-Request-ID propagation, timing, and request logging.

    Enforces that:
    1. Every request has a non-empty, validated correlation ID.
    2. Incoming safe X-Request-ID headers are preserved; malformed or missing headers generate a UUID.
    3. The correlation ID is added to response headers and request state.
    4. Request lifecycle timings are logged without ever exposing credentials, API keys, or raw payloads.
    """

    async def dispatch(self, request: Request, call_next: Callable[[Request], Response]) -> Response:
        incoming_id = request.headers.get("X-Request-ID", "").strip()

        if incoming_id and _SAFE_REQUEST_ID_REGEX.match(incoming_id):
            request_id = incoming_id
        else:
            request_id = str(uuid.uuid4())

        # Store in request state and contextvar
        request.state.request_id = request_id
        token = request_id_ctx_var.set(request_id)

        start_time = time.perf_counter()
        safe_path = request.url.path
        method = request.method

        logger.info("HTTP request started: %s %s [req_id=%s]", method, safe_path, request_id)

        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error(
                "HTTP request failed with unhandled exception after %.2fms: %s %s [req_id=%s]: %s",
                duration_ms,
                method,
                safe_path,
                request_id,
                type(exc).__name__,
            )
            request_id_ctx_var.reset(token)
            raise

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        response.headers["X-Request-ID"] = request_id

        logger.info(
            "HTTP request completed in %.2fms with status %d: %s %s [req_id=%s]",
            duration_ms,
            response.status_code,
            method,
            safe_path,
            request_id,
        )

        request_id_ctx_var.reset(token)
        return response

