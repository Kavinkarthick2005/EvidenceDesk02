"""User persistence model for EvidenceDesk principals."""

from datetime import datetime
from typing import TYPE_CHECKING
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.api_key import APIKey
    from app.models.document import Document
    from app.models.workspace import WorkspaceMember

DEFAULT_SYSTEM_USER_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")


class User(Base):
    """Represents a human user or automated machine principal in EvidenceDesk."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Primary UUID identifier for the principal.",
    )
    email: Mapped[str | None] = mapped_column(
        sa.String(255),
        nullable=True,
        unique=True,
        index=True,
        doc="Unique email address for human users (optional for machine principals).",
    )
    display_name: Mapped[str] = mapped_column(
        sa.String(255),
        nullable=False,
        doc="Human-readable display name or service name.",
    )
    is_active: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
        index=True,
        doc="Whether this principal account is active.",
    )
    is_superuser: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=False,
        doc="Whether this principal possesses global administrative evaluation privileges.",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
        index=True,
        doc="Timestamp recording when the user was created.",
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
        doc="Timestamp recording when the user was last modified.",
    )

    # Relationships
    memberships: Mapped[list["WorkspaceMember"]] = relationship(
        "WorkspaceMember",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    api_keys: Mapped[list["APIKey"]] = relationship(
        "APIKey",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    documents: Mapped[list["Document"]] = relationship(
        "Document",
        back_populates="created_by_user",
        foreign_keys="[Document.created_by_user_id]",
    )

    def __repr__(self) -> str:
        return (
            f"<User(id={self.id}, email='{self.email}', display_name='{self.display_name}', "
            f"is_active={self.is_active}, is_superuser={self.is_superuser})>"
        )

