"""Administrative audit logging service with strict secret scrubbing and transactional isolation."""

import logging
import re
from typing import Any
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.api.middleware import get_current_request_id
from app.models.audit_log import AuditLog

logger = logging.getLogger(__name__)

# Explicitly allowlisted non-secret keys permitted in persisted audit details
ALLOWED_AUDIT_DETAIL_KEYS: frozenset[str] = frozenset({
    "name",
    "slug",
    "role",
    "previous_role",
    "new_role",
    "is_active",
    "previous_is_active",
    "key_prefix",
    "scopes",
    "requested_scopes",
    "grace_period_seconds",
    "expires_at",
    "replaced_key_id",
    "successor_key_id",
    "revoked_keys_count",
    "target_user_id",
    "reason",
    "required_scope",
})

FORBIDDEN_AUDIT_KEY_FRAGMENTS: tuple[str, ...] = (
    "secret",
    "password",
    "token",
    "authorization",
    "hashed",
    "raw_key",
    "api_key",
    "content",
    "text",
    "email",
)

RAW_SECRET_PATTERN = re.compile(r"ed_[a-z0-9]+_[a-z0-9]{8,16}_[A-Za-z0-9_-]{16,}")
BEARER_TOKEN_PATTERN = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{8,}")


def _scrub_scalar_string(value: str, *, max_len: int = 256) -> str:
    scrubbed = RAW_SECRET_PATTERN.sub("[REDACTED_KEY]", value)
    scrubbed = BEARER_TOKEN_PATTERN.sub("Bearer [REDACTED]", scrubbed)
    return scrubbed[:max_len]


def sanitize_audit_details(details: dict[str, Any] | None) -> dict[str, Any]:
    """Restrict audit log details strictly to allowlisted non-secret scalar/flat-list metadata fields."""
    if not details:
        return {}

    sanitized: dict[str, Any] = {}
    for key, val in details.items():
        clean_key = str(key).strip()
        lowered = clean_key.lower()
        if clean_key not in ALLOWED_AUDIT_DETAIL_KEYS:
            continue
        if any(frag in lowered for frag in FORBIDDEN_AUDIT_KEY_FRAGMENTS) and clean_key != "replaced_key_id":
            continue

        # Never serialize nested dicts or arbitrary container objects inside allowed fields.
        if isinstance(val, dict):
            continue
        if isinstance(val, uuid.UUID):
            sanitized[clean_key] = str(val)
        elif isinstance(val, list):
            safe_items: list[str | int | float | bool] = []
            for item in val[:50]:
                if isinstance(item, (dict, list, tuple, set)):
                    continue
                if isinstance(item, (bool, int, float)):
                    safe_items.append(item)
                elif isinstance(item, uuid.UUID):
                    safe_items.append(str(item))
                elif item is not None:
                    safe_items.append(_scrub_scalar_string(str(item), max_len=128))
            sanitized[clean_key] = safe_items
        elif isinstance(val, (bool, int, float)) or val is None:
            sanitized[clean_key] = val
        else:
            sanitized[clean_key] = _scrub_scalar_string(str(val), max_len=256)

    return sanitized


def _resolve_request_id() -> str | None:
    req_id = get_current_request_id()
    if not req_id or req_id == "-":
        return None
    return req_id[:64]


def record_audit_success(
    db: Session,
    *,
    workspace_id: uuid.UUID | None,
    actor_user_id: uuid.UUID | None,
    actor_api_key_id: uuid.UUID | None,
    action: str,
    target_type: str,
    target_id: str | uuid.UUID | None = None,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    """Stage a success audit log entry inside the active mutation transaction.

    Because this shares `db`, if the surrounding mutation transaction rolls back,
    the success audit log rolls back atomically with it.
    """
    entry = AuditLog(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        actor_user_id=actor_user_id,
        actor_api_key_id=actor_api_key_id,
        action=action[:64],
        target_type=target_type[:64],
        target_id=str(target_id)[:128] if target_id is not None else None,
        outcome="success",
        request_id=_resolve_request_id(),
        details=sanitize_audit_details(details),
    )
    db.add(entry)
    return entry


def record_audit_denial(
    db: Session,
    *,
    workspace_id: uuid.UUID | None,
    actor_user_id: uuid.UUID | None,
    actor_api_key_id: uuid.UUID | None,
    action: str,
    target_type: str,
    target_id: str | uuid.UUID | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Persist an authorization or invariant denial in an isolated transaction.

    Uses a separate database session bound to the same Engine/Connection so that
    rolling back the caller's failed request session does not discard the denial audit record.
    """
    try:
        bind = db.get_bind()
        if bind is None:
            return
        if not sa.inspect(bind).has_table("audit_logs"):
            return

        # Use a dedicated engine session if possible so caller rollback never touches it
        engine = getattr(bind, "engine", bind)
        isolated_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
        with isolated_factory() as audit_session:
            entry = AuditLog(
                id=uuid.uuid4(),
                workspace_id=workspace_id,
                actor_user_id=actor_user_id,
                actor_api_key_id=actor_api_key_id,
                action=action[:64],
                target_type=target_type[:64],
                target_id=str(target_id)[:128] if target_id is not None else None,
                outcome="denied",
                request_id=_resolve_request_id(),
                details=sanitize_audit_details(details),
            )
            audit_session.add(entry)
            audit_session.commit()
    except Exception as exc:
        logger.warning("Failed to persist denial audit entry for action '%s': %s", action, type(exc).__name__)
