"""APIKey persistence model for workspace-bound, principal-attributed authentication."""

from datetime import datetime
from typing import TYPE_CHECKING
import uuid

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.user import User
    from app.models.workspace import Workspace


class APIKey(Base):
    """Represents a hashed, cryptographically secure credential bound to a user and workspace."""

    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Primary UUID identifier for the API key metadata record.",
    )
    key_prefix: Mapped[str] = mapped_column(
        sa.String(16),
        nullable=False,
        index=True,
        doc="Public key prefix (e.g., 'ed_live_a1b2') used for fast O(1) indexed lookup.",
    )
    hashed_secret: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
        unique=True,
        index=True,
        doc="Cryptographic hash digest (SHA-256) of the secret credential token.",
    )
    name: Mapped[str] = mapped_column(
        sa.String(100),
        nullable=False,
        doc="Human-readable label for credential identification (e.g., 'CI Ingestion Key').",
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("users.id", ondelete="CASCADE", name="fk_api_keys_user_id_users"),
        nullable=False,
        index=True,
        doc="Foreign key to the owner User principal.",
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("workspaces.id", ondelete="CASCADE", name="fk_api_keys_workspace_id_workspaces"),
        nullable=False,
        index=True,
        doc="Foreign key to the bound Workspace.",
    )
    scopes: Mapped[list[str]] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=False,
        default=lambda: ["documents:read", "documents:write", "qa:answer"],
        doc="Explicit permission scopes requested for this credential.",
    )
    is_active: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
        index=True,
        doc="Whether this credential is active.",
    )
    expires_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
        doc="Optional expiration timestamp after which the credential is automatically invalid.",
    )
    last_used_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
        doc="Timestamp recording when this key was last used to authenticate an API request.",
    )
    replaced_by_key_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("api_keys.id", ondelete="SET NULL", name="fk_api_keys_replaced_by_key_id_api_keys"),
        nullable=True,
        doc="Optional replacement key UUID populated when this credential is rotated.",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
        doc="Timestamp recording when the credential was created.",
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="api_keys")
    workspace: Mapped["Workspace"] = relationship("Workspace", back_populates="api_keys")

    __table_args__ = (
        sa.ForeignKeyConstraint(
            ["workspace_id", "user_id"],
            ["workspace_memberships.workspace_id", "workspace_memberships.user_id"],
            ondelete="CASCADE",
            name="fk_api_keys_workspace_user_membership",
        ),
    )

    def __repr__(self) -> str:
        # Strict secret redaction: never expose hashed_secret in logs or representations
        return (
            f"<APIKey(id={self.id}, prefix='{self.key_prefix}', name='{self.name}', "
            f"user_id={self.user_id}, workspace_id={self.workspace_id}, is_active={self.is_active})>"
        )

