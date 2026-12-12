"""Structured logging configuration, correlation context propagation, and log sanitization."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any, Iterator

# Correlation context variables (request correlation vs background ingestion correlation)
request_id_ctx_var: ContextVar[str] = ContextVar("request_id", default="-")
job_id_ctx_var: ContextVar[str] = ContextVar("job_id", default="-")
document_id_ctx_var: ContextVar[str] = ContextVar("document_id", default="-")
attempt_number_ctx_var: ContextVar[int | None] = ContextVar("attempt_number", default=None)
workspace_id_ctx_var: ContextVar[str] = ContextVar("workspace_id", default="-")

# Patterns redacted from all structured log strings
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bed_[a-z0-9]{2,8}_[A-Za-z0-9_\-]{8,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(postgresql(?:\+\w+)?://[^:\s/@]+:)[^@\s]+(@)"), r"\1[REDACTED]\2"),
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(x-api-key\s*[:=]\s*)\S+"), r"\1[REDACTED]"),
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def get_current_request_id() -> str:
    """Return active request correlation ID or '-' outside a request."""
    return request_id_ctx_var.get()


def sanitize_log_value(value: Any, *, max_len: int = 256) -> str:
    """Strip control characters, mask known secret patterns, and bound string length."""
    if value is None:
        return ""
    text = str(value)
    text = _CONTROL_CHARS_RE.sub(" ", text)
    for pattern, repl in _SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text


@contextmanager
def ingestion_log_context(
    *,
    job_id: Any,
    document_id: Any,
    attempt_number: int | None,
    workspace_id: Any,
) -> Iterator[None]:
    """Bind worker job correlation fields without altering `request_id_ctx_var`."""
    t_job = job_id_ctx_var.set(str(job_id) if job_id is not None else "-")
    t_doc = document_id_ctx_var.set(str(document_id) if document_id is not None else "-")
    t_att = attempt_number_ctx_var.set(attempt_number)
    t_ws = workspace_id_ctx_var.set(str(workspace_id) if workspace_id is not None else "-")
    try:
        yield
    finally:
        workspace_id_ctx_var.reset(t_ws)
        attempt_number_ctx_var.reset(t_att)
        document_id_ctx_var.reset(t_doc)
        job_id_ctx_var.reset(t_job)


class RequestIDFilter(logging.Filter):
    """Inject request and ingestion correlation fields into every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id") or getattr(record, "request_id", None) in (None, "-"):
            record.request_id = get_current_request_id()
        if not hasattr(record, "job_id"):
            val = job_id_ctx_var.get()
            if val != "-":
                record.job_id = val
        if not hasattr(record, "document_id"):
            val = document_id_ctx_var.get()
            if val != "-":
                record.document_id = val
        if not hasattr(record, "attempt_number"):
            val = attempt_number_ctx_var.get()
            if val is not None:
                record.attempt_number = val
        if not hasattr(record, "workspace_id"):
            val = workspace_id_ctx_var.get()
            if val != "-":
                record.workspace_id = val
        return True


class StructuredJSONFormatter(logging.Formatter):
    """Single-line JSON formatter with sanitized fields and zero sensitive payload exposure."""

    _FIELDS: tuple[str, ...] = (
        "event",
        "request_id",
        "method",
        "route",
        "status_code",
        "duration_ms",
        "error_code",
        "document_id",
        "job_id",
        "attempt_number",
        "workspace_id",
    )

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        payload: dict[str, Any] = {
            "timestamp": ts,
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", None) or "app.log",
            "message": sanitize_log_value(record.getMessage(), max_len=512),
        }
        for key in self._FIELDS:
            if key == "event":
                continue
            val = getattr(record, key, None)
            if val is not None and val != "-":
                if isinstance(val, (int, float)):
                    payload[key] = round(val, 3) if isinstance(val, float) else val
                else:
                    payload[key] = sanitize_log_value(val, max_len=128)
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def configure_logging(
    *,
    log_level: str = "INFO",
    log_format: str = "auto",
    app_env: str = "development",
) -> None:
    """Configure root logging cleanly with correlation filters and optional JSON formatting."""
    resolved_fmt = log_format.lower().strip()
    if resolved_fmt == "auto":
        resolved_fmt = "json" if app_env.lower().strip() == "production" else "text"

    root_logger = logging.getLogger()
    numeric_level = getattr(logging, log_level.upper().strip(), logging.INFO)
    root_logger.setLevel(numeric_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler()
        root_logger.addHandler(handler)

    req_filter = next((f for f in root_logger.filters if isinstance(f, RequestIDFilter)), None)
    if req_filter is None:
        req_filter = RequestIDFilter()
        root_logger.addFilter(req_filter)

    formatter: logging.Formatter
    if resolved_fmt == "json":
        formatter = StructuredJSONFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s] [req=%(request_id)s] %(message)s"
        )

    for handler in root_logger.handlers:
        if not any(isinstance(f, RequestIDFilter) for f in handler.filters):
            handler.addFilter(req_filter)
        handler.setFormatter(formatter)

    # Prevent SQLAlchemy/HTTP client libraries from logging raw SQL parameters or auth headers at INFO
    for noisy_logger in ("sqlalchemy.engine", "httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy_logger).setLevel(max(numeric_level, logging.WARNING))
