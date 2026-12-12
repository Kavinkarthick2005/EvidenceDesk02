"""ASGI Observability middleware: Request correlation IDs, structured request logging, and HTTP metrics."""

from __future__ import annotations

import logging
import re
import time
from typing import Callable
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.core.config import get_settings
from app.core.logging import (
    RequestIDFilter,
    get_current_request_id,
    request_id_ctx_var,
)
from app.core.metrics import metrics_registry
from app.core.resource_protection import (
    BoundedTokenBucketLimiter,
    extract_client_ip,
    parse_trusted_proxy_cidrs,
)

__all__ = [
    "RequestIDFilter",
    "RequestIDMiddleware",
    "get_current_request_id",
    "request_id_ctx_var",
]

logger = logging.getLogger(__name__)

# Sanitization regex for client-supplied correlation IDs (alphanumeric, hyphens, underscores, dots; 1-64 chars)
_SAFE_REQUEST_ID_REGEX = re.compile(r"^[a-zA-Z0-9_\-\.]{1,64}$")
_KNOWN_METHODS: frozenset[str] = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})


class _PayloadTooLargeError(Exception):
    """Internal signal raised when streaming request body exceeds configured upload limit."""


def _contains_payload_too_large(exc: BaseException) -> bool:
    if isinstance(exc, _PayloadTooLargeError):
        return True
    sub = getattr(exc, "exceptions", None)
    if sub:
        return any(_contains_payload_too_large(e) for e in sub)
    return False


def _normalized_route_label(request: Request, status_code: int) -> str:
    route_obj = request.scope.get("route")
    route_path = getattr(route_obj, "path", None)
    if isinstance(route_path, str) and route_path:
        return route_path
    if status_code == 404:
        return "unmatched"
    return "unknown"


def _status_class(status_code: int) -> str:
    if 200 <= status_code < 600:
        return f"{status_code // 100}xx"
    return "other"


class RequestIDMiddleware(BaseHTTPMiddleware):
    """ASGI Middleware managing X-Request-ID propagation, normalized HTTP metrics, and single-event logging."""

    async def dispatch(self, request: Request, call_next: Callable[[Request], Response]) -> Response:
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        if incoming_id and _SAFE_REQUEST_ID_REGEX.match(incoming_id):
            request_id = incoming_id
        else:
            request_id = str(uuid.uuid4())

        request.state.request_id = request_id
        token = request_id_ctx_var.set(request_id)

        settings_provider = request.app.dependency_overrides.get(get_settings, get_settings)
        settings = settings_provider()
        metrics_enabled = bool(getattr(settings, "METRICS_ENABLED", True))

        start_time = time.perf_counter()
        raw_method = (request.method or "OTHER").upper()
        method_label = raw_method if raw_method in _KNOWN_METHODS else "OTHER"

        if metrics_enabled:
            metrics_registry.http_requests_in_flight.inc()

        status_code = 500
        errored = False
        try:
            # 1. Pre-authentication rate limiting before DB/auth/multipart parsing
            if getattr(settings, "RATE_LIMIT_ENABLED", True):
                limiter = getattr(request.app.state, "rate_limiter", None)
                if limiter is None:
                    limiter = BoundedTokenBucketLimiter(max_buckets=settings.RATE_LIMIT_MAX_BUCKETS)
                    request.app.state.rate_limiter = limiter
                trusted = parse_trusted_proxy_cidrs(getattr(settings, "TRUSTED_PROXY_CIDRS", ()))
                peer_host = request.client.host if request.client else None
                client_ip = extract_client_ip(
                    peer_host,
                    request.headers.get("X-Forwarded-For"),
                    trusted,
                )
                req_path = request.url.path
                if req_path in ("/health", "/ready"):
                    allowed, retry_after = limiter.consume_many(
                        [(f"health:{client_ip}", int(settings.RATE_LIMIT_HEALTH_RPM))],
                        tier="health",
                    )
                else:
                    allowed, retry_after = limiter.consume_many(
                        [(f"preauth:{client_ip}", int(settings.RATE_LIMIT_PREAUTH_RPM))],
                        tier="preauth",
                    )
                if not allowed:
                    status_code = 429
                    if metrics_enabled:
                        metrics_registry.http_errors_total.inc(error_code="rate_limit_exceeded", status_class="4xx")
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "Rate limit exceeded. Retry shortly.", "request_id": request_id},
                        headers={"X-Request-ID": request_id, "Retry-After": str(retry_after)},
                    )

            # 2. Pre-multipart Content-Length & receive-level body-size guard on document uploads
            body_limit_exceeded = False
            if method_label == "POST" and request.url.path == "/documents":
                max_body_bytes = int(settings.MAX_UPLOAD_SIZE_MB) * 1024 * 1024 + 1_048_576
                raw_cl = request.headers.get("Content-Length")
                if raw_cl is not None:
                    try:
                        cl_val = int(raw_cl)
                    except ValueError:
                        cl_val = -1
                    if cl_val < 0:
                        status_code = 400
                        return JSONResponse(
                            status_code=400,
                            content={"detail": "Invalid Content-Length header.", "request_id": request_id},
                            headers={"X-Request-ID": request_id},
                        )
                    if cl_val > max_body_bytes:
                        status_code = 413
                        if metrics_enabled:
                            metrics_registry.http_errors_total.inc(error_code="payload_too_large", status_class="4xx")
                        return JSONResponse(
                            status_code=413,
                            content={
                                "detail": f"Document size exceeds configured maximum of {settings.MAX_UPLOAD_SIZE_MB} MB.",
                                "request_id": request_id,
                            },
                            headers={"X-Request-ID": request_id},
                        )

                received_bytes = 0
                orig_receive = request.receive

                async def _limited_receive() -> dict:
                    nonlocal received_bytes, body_limit_exceeded
                    message = await orig_receive()
                    if message.get("type") == "http.request":
                        body = message.get("body") or b""
                        received_bytes += len(body)
                        if received_bytes > max_body_bytes:
                            body_limit_exceeded = True
                            raise _PayloadTooLargeError()
                    return message

                request._receive = _limited_receive

            response = await call_next(request)
            if body_limit_exceeded:
                status_code = 413
                if metrics_enabled:
                    metrics_registry.http_errors_total.inc(error_code="payload_too_large", status_class="4xx")
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": f"Document size exceeds configured maximum of {settings.MAX_UPLOAD_SIZE_MB} MB.",
                        "request_id": request_id,
                    },
                    headers={"X-Request-ID": request_id},
                )
            status_code = int(response.status_code)
            response.headers["X-Request-ID"] = request_id
            return response
        except BaseException as exc:
            if body_limit_exceeded or _contains_payload_too_large(exc):
                status_code = 413
                if metrics_enabled:
                    metrics_registry.http_errors_total.inc(error_code="payload_too_large", status_class="4xx")
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": f"Document size exceeds configured maximum of {settings.MAX_UPLOAD_SIZE_MB} MB.",
                        "request_id": request_id,
                    },
                    headers={"X-Request-ID": request_id},
                )
            errored = True
            status_code = 500
            duration_s = max(0.0, time.perf_counter() - start_time)
            route_label = _normalized_route_label(request, status_code)
            logger.error(
                "HTTP request failed: %s %s (%s)",
                method_label,
                route_label,
                type(exc).__name__,
                extra={
                    "event": "http.request.failed",
                    "request_id": request_id,
                    "method": method_label,
                    "route": route_label,
                    "status_code": status_code,
                    "duration_ms": duration_s * 1000.0,
                    "error_code": type(exc).__name__,
                },
            )
            raise
        finally:
            duration_s = max(0.0, time.perf_counter() - start_time)
            route_label = _normalized_route_label(request, status_code)
            s_class = _status_class(status_code)

            if metrics_enabled:
                metrics_registry.http_requests_in_flight.dec()
                metrics_registry.http_requests_total.inc(
                    method=method_label,
                    route=route_label,
                    status_class=s_class,
                )
                metrics_registry.http_request_duration_seconds.observe(
                    duration_s,
                    method=method_label,
                    route=route_label,
                    status_class=s_class,
                )

            if not errored:
                logger.info(
                    "HTTP request completed: %s %s status=%d duration_ms=%.2f",
                    method_label,
                    route_label,
                    status_code,
                    duration_s * 1000.0,
                    extra={
                        "event": "http.request.completed",
                        "request_id": request_id,
                        "method": method_label,
                        "route": route_label,
                        "status_code": status_code,
                        "duration_ms": duration_s * 1000.0,
                    },
                )

            request_id_ctx_var.reset(token)
