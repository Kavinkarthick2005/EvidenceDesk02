"""Append-only administrative audit log persistence model."""

from datetime import datetime
from typing import Any
import uuid

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class AuditLog(Base):
    """Records security-sensitive tenant management actions and authorization denials.

    Limitation: Application-level append-only auditing enforces no update/delete API
    endpoints, but relies on database role permissions (e.g. revoking UPDATE/DELETE
    on audit_logs from the runtime DB role) for tamper resistance against direct SQL access.
    """

    __tablename__ = "audit_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Primary UUID identifier for the audit log entry.",
    )
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("workspaces.id", ondelete="SET NULL", name="fk_audit_logs_workspace_id_workspaces"),
        nullable=True,
        index=True,
        doc="Workspace associated with the audited event, if applicable.",
    )
    actor_user_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("users.id", ondelete="SET NULL", name="fk_audit_logs_actor_user_id_users"),
        nullable=True,
        index=True,
        doc="Acting user principal UUID.",
    )
    actor_api_key_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("api_keys.id", ondelete="SET NULL", name="fk_audit_logs_actor_api_key_id_api_keys"),
        nullable=True,
        index=True,
        doc="Acting DB-backed API key UUID, if applicable.",
    )
    action: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
        doc="Canonical action identifier (e.g., 'api_key.create', 'member.role_update').",
    )
    target_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        doc="Target resource type (e.g., 'workspace', 'workspace_member', 'api_key', 'user').",
    )
    target_id: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
        doc="Target resource identifier.",
    )
    outcome: Mapped[str] = mapped_column(
        sa.String(16),
        nullable=False,
        doc="Event outcome: 'success' or 'denied'.",
    )
    request_id: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        index=True,
        doc="Correlation X-Request-ID associated with the HTTP request.",
    )
    details: Mapped[dict[str, Any]] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=False,
        default=dict,
        doc="Strictly allowlisted non-secret metadata dictionary.",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
        index=True,
        doc="Timezone-aware timestamp when the audit record was persisted.",
    )

    __table_args__ = (
        sa.Index("ix_audit_logs_workspace_created", "workspace_id", "created_at"),
        sa.Index("ix_audit_logs_actor_created", "actor_user_id", "created_at"),
        sa.Index("ix_audit_logs_action_created", "action", "created_at"),
        sa.CheckConstraint("outcome IN ('success', 'denied')", name="check_audit_log_outcome_valid"),
    )
