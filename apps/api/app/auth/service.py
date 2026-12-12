"""Authentication service for validating API keys and assembling verified SecurityContext."""

from datetime import datetime, timezone
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.auth.crypto import parse_raw_api_key, verify_secret
from app.auth.permissions import get_effective_scopes
from app.auth.schemas import SecurityContext
from app.models.api_key import APIKey
from app.models.user import User
from app.models.workspace import Workspace, WorkspaceMember


class AuthenticationError(Exception):
    """Base exception for authentication failures."""

    def __init__(self, detail: str = "Invalid authentication credentials."):
        super().__init__(detail)
        self.detail = detail


def authenticate_api_key(
    db: Session,
    raw_key: str,
    update_last_used: bool = True,
) -> SecurityContext:
    """Authenticate an incoming API key token and construct an authoritative SecurityContext.

    Security checks:
    1. Parse token into lookup prefix and secret.
    2. Lookup active API key records by prefix.
    3. Constant-time verify SHA-256 secret.
    4. Verify key has not expired.
    5. Verify owner user is active.
    6. Verify bound workspace is active.
    7. Verify workspace membership exists and is active.
    8. Compute effective scopes via intersection: key.scopes ∩ role_permissions(membership.role).
    9. Optionally update last_used_at timestamp.
    """
    parsed = parse_raw_api_key(raw_key)
    if not parsed:
        raise AuthenticationError("Invalid API key format.")

    lookup_prefix, raw_secret = parsed

    # 1. Look up keys with matching prefix
    stmt = (
        sa.select(APIKey, User, Workspace, WorkspaceMember)
        .join(User, APIKey.user_id == User.id)
        .join(Workspace, APIKey.workspace_id == Workspace.id)
        .join(
            WorkspaceMember,
            sa.and_(
                WorkspaceMember.workspace_id == APIKey.workspace_id,
                WorkspaceMember.user_id == APIKey.user_id,
            ),
        )
        .where(
            APIKey.key_prefix == lookup_prefix,
            APIKey.is_active.is_(True),
        )
    )
    rows = db.execute(stmt).all()
    if not rows:
        raise AuthenticationError("Invalid or inactive API key.")

    # 2. Match secret in constant time
    matched_entry = None
    for key, user, ws, member in rows:
        if verify_secret(raw_secret, key.hashed_secret):
            matched_entry = (key, user, ws, member)
            break

    if not matched_entry:
        raise AuthenticationError("Invalid API key credentials.")

    key, user, ws, member = matched_entry

    # 3. Expiration check
    now = datetime.now(timezone.utc)
    if key.expires_at is not None:
        key_expires = key.expires_at if key.expires_at.tzinfo else key.expires_at.replace(tzinfo=timezone.utc)
        if key_expires < now:
            raise AuthenticationError("API key has expired.")

    # 4. User active check
    if not user.is_active:
        raise AuthenticationError("User account is inactive or disabled.")

    # 5. Workspace active check
    if not ws.is_active:
        raise AuthenticationError("Workspace is inactive or suspended.")

    # 6. Membership active check (revoked membership invalidates key immediately)
    if not member.is_active:
        raise AuthenticationError("Workspace membership is inactive or revoked.")

    # 7. Effective scopes calculation (workspace role ceiling; superuser only unlocks explicit global scopes)
    effective_scopes = get_effective_scopes(
        member.role,
        key.scopes,
        is_superuser=user.is_superuser,
    )

    # 8. Update last_used_at
    if update_last_used:
        key.last_used_at = now
        try:
            db.commit()
        except Exception:
            db.rollback()

    return SecurityContext(
        user_id=user.id,
        workspace_id=ws.id,
        role=member.role,
        effective_scopes=effective_scopes,
        is_superuser=user.is_superuser,
        api_key_id=key.id,
        is_legacy_static=False,
    )

