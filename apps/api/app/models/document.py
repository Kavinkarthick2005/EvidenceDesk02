"""Document persistence model and lifecycle states for EvidenceDesk."""

from datetime import datetime
from enum import StrEnum
import uuid

from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.chunk import Chunk
    from app.models.user import User
    from app.models.workspace import Workspace

DEFAULT_WORKSPACE_ID = uuid.UUID("00000000-0000-0000-0000-000000000002")


class DocumentStatus(StrEnum):
    """Lifecycle states of an ingested document."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class Document(Base):
    """Represents a persisted document tracked by EvidenceDesk.

    Physical file contents are stored externally in blob/object storage identified
    by `storage_key`. This model tracks file metadata, content hash, ingestion status,
    and timestamps.
    """

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Primary UUID identifier for the document.",
    )
    original_filename: Mapped[str] = mapped_column(
        sa.String(255),
        nullable=False,
        doc="Original uploaded filename as provided by the client.",
    )
    content_type: Mapped[str] = mapped_column(
        sa.String(100),
        nullable=False,
        doc="Validated MIME media type (e.g., application/pdf, text/markdown, text/plain).",
    )
    size_bytes: Mapped[int] = mapped_column(
        sa.BigInteger,
        nullable=False,
        doc="Size of the raw document file in bytes (must be non-negative).",
    )
    sha256: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
        doc="Hex-encoded SHA-256 digest of file contents for deduplication and integrity verification.",
    )
    storage_key: Mapped[str] = mapped_column(
        sa.String(512),
        nullable=False,
        unique=True,
        doc="Unique internal storage path/key decoupling file persistence from untrusted filenames.",
    )
    status: Mapped[DocumentStatus] = mapped_column(
        sa.Enum(
            DocumentStatus,
            native_enum=False,
            length=32,
            create_constraint=False,
            values_callable=lambda obj: [e.value for e in obj],
        ),
        nullable=False,
        default=DocumentStatus.UPLOADED,
        index=True,
        doc="Current lifecycle state of the document.",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
        index=True,
        doc="Timezone-aware timestamp recording when the record was created.",
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
        doc="Timezone-aware timestamp recording when the record was last modified.",
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("workspaces.id", ondelete="RESTRICT", name="fk_documents_workspace_id_workspaces"),
        nullable=False,
        default=DEFAULT_WORKSPACE_ID,
        index=True,
        doc="Foreign key to the owning Workspace.",
    )
    created_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("users.id", ondelete="SET NULL", name="fk_documents_created_by_user_id_users"),
        nullable=True,
        doc="Optional user UUID who uploaded the document.",
    )

    # Relationships
    workspace: Mapped["Workspace"] = relationship(
        "Workspace",
        back_populates="documents",
        foreign_keys=[workspace_id],
    )
    created_by_user: Mapped["User | None"] = relationship(
        "User",
        back_populates="documents",
        foreign_keys=[created_by_user_id],
    )
    chunks: Mapped[list["Chunk"]] = relationship(
        "Chunk",
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="Chunk.chunk_index",
        foreign_keys="[Chunk.document_id]",
    )

    __table_args__ = (
        sa.UniqueConstraint(
            "id",
            "workspace_id",
            name="uq_documents_id_workspace",
        ),
        sa.Index(
            "ix_documents_workspace_status",
            "workspace_id",
            "status",
        ),
        sa.CheckConstraint(
            "size_bytes >= 0",
            name="check_document_size_non_negative",
        ),
        sa.CheckConstraint(
            "status IN ('uploaded', 'processing', 'ready', 'failed')",
            name="check_document_status_valid",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<Document(id={self.id}, filename='{self.original_filename}', "
            f"status='{self.status}', size_bytes={self.size_bytes})>"
        )
