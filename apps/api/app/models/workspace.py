"""Workspace and membership persistence models for EvidenceDesk tenant isolation."""

from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.api_key import APIKey
    from app.models.document import Document
    from app.models.user import User

DEFAULT_SYSTEM_USER_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")
DEFAULT_WORKSPACE_ID = uuid.UUID("00000000-0000-0000-0000-000000000002")


class WorkspaceRole(StrEnum):
    """Role-based access levels within a workspace."""

    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"


class Workspace(Base):
    """Represents a strictly isolated tenant workspace in EvidenceDesk."""

    __tablename__ = "workspaces"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Primary UUID identifier for the workspace.",
    )
    name: Mapped[str] = mapped_column(
        sa.String(255),
        nullable=False,
        doc="Human-readable workspace name.",
    )
    slug: Mapped[str] = mapped_column(
        sa.String(100),
        nullable=False,
        unique=True,
        index=True,
        doc="URL-safe unique identifier slug.",
    )
    created_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("users.id", ondelete="SET NULL", name="fk_workspaces_created_by_user_id_users"),
        nullable=True,
        doc="Optional user UUID who provisioned the workspace.",
    )
    is_active: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
        index=True,
        doc="Whether this workspace is active.",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
        index=True,
        doc="Timestamp recording when the workspace was created.",
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
        doc="Timestamp recording when the workspace was last modified.",
    )

    # Relationships
    members: Mapped[list["WorkspaceMember"]] = relationship(
        "WorkspaceMember",
        back_populates="workspace",
        cascade="all, delete-orphan",
    )
    api_keys: Mapped[list["APIKey"]] = relationship(
        "APIKey",
        back_populates="workspace",
        cascade="all, delete-orphan",
    )
    documents: Mapped[list["Document"]] = relationship(
        "Document",
        back_populates="workspace",
        cascade="all, delete-orphan",
        foreign_keys="[Document.workspace_id]",
    )

    def __repr__(self) -> str:
        return f"<Workspace(id={self.id}, slug='{self.slug}', name='{self.name}', is_active={self.is_active})>"


class WorkspaceMember(Base):
    """Binds a principal to a workspace with role-based access control."""

    __tablename__ = "workspace_memberships"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Primary UUID identifier for the membership.",
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("workspaces.id", ondelete="CASCADE", name="fk_memberships_workspace_id_workspaces"),
        nullable=False,
        index=True,
        doc="Foreign key to the parent Workspace.",
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("users.id", ondelete="CASCADE", name="fk_memberships_user_id_users"),
        nullable=False,
        index=True,
        doc="Foreign key to the member User.",
    )
    role: Mapped[WorkspaceRole] = mapped_column(
        sa.Enum(
            WorkspaceRole,
            native_enum=False,
            length=32,
            create_constraint=False,
            values_callable=lambda obj: [e.value for e in obj],
        ),
        nullable=False,
        default=WorkspaceRole.MEMBER,
        doc="Role tier assigned to the member.",
    )
    is_active: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
        index=True,
        doc="Whether this membership is active (allows soft-revocation with audit trail).",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
        doc="Timestamp recording when the membership was granted.",
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
        doc="Timestamp recording when the membership was last modified.",
    )

    # Relationships
    workspace: Mapped["Workspace"] = relationship("Workspace", back_populates="members")
    user: Mapped["User"] = relationship("User", back_populates="memberships")

    __table_args__ = (
        sa.UniqueConstraint(
            "workspace_id",
            "user_id",
            name="uq_memberships_workspace_user",
        ),
        sa.CheckConstraint(
            "role IN ('owner', 'admin', 'member', 'viewer')",
            name="check_membership_role_valid",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<WorkspaceMember(workspace_id={self.workspace_id}, user_id={self.user_id}, "
            f"role='{self.role}', is_active={self.is_active})>"
        )

