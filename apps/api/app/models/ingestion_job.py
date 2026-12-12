"""Durable PostgreSQL ingestion job persistence model and lifecycle state machine."""

from datetime import datetime
from enum import StrEnum
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class IngestionJobStatus(StrEnum):
    """Lifecycle states of a durable document ingestion job.

    Transitions:
        QUEUED -> RUNNING | CANCELLED
        RUNNING -> SUCCEEDED | RETRY_WAIT | FAILED | CANCELLED
        RETRY_WAIT -> RUNNING | CANCELLED
    """

    QUEUED = "queued"
    RUNNING = "running"
    RETRY_WAIT = "retry_wait"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


ACTIVE_JOB_STATUSES: tuple[str, ...] = (
    IngestionJobStatus.QUEUED.value,
    IngestionJobStatus.RUNNING.value,
    IngestionJobStatus.RETRY_WAIT.value,
)

TERMINAL_JOB_STATUSES: tuple[str, ...] = (
    IngestionJobStatus.SUCCEEDED.value,
    IngestionJobStatus.FAILED.value,
    IngestionJobStatus.CANCELLED.value,
)


class IngestionJob(Base):
    """PostgreSQL-backed durable queue record tracking document ingestion execution attempts.

    Delivery semantics:
        Provides at-least-once execution with attempt-token CAS fencing and
        idempotent chunk/embedding replacement.
    """

    __tablename__ = "ingestion_jobs"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Primary UUID identifier for the ingestion job.",
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("workspaces.id", ondelete="CASCADE", name="fk_ingestion_jobs_workspace_id_workspaces"),
        nullable=False,
        doc="Owning workspace UUID matching the target document's workspace.",
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey("documents.id", ondelete="CASCADE", name="fk_ingestion_jobs_document_id_documents"),
        nullable=False,
        doc="Target document UUID queued for ingestion.",
    )
    status: Mapped[IngestionJobStatus] = mapped_column(
        sa.Enum(
            IngestionJobStatus,
            native_enum=False,
            length=32,
            create_constraint=False,
            values_callable=lambda obj: [e.value for e in obj],
        ),
        nullable=False,
        default=IngestionJobStatus.QUEUED,
        doc="Current durable job lifecycle state.",
    )
    attempt_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
        server_default="0",
        doc="Number of claimed execution attempts started so far.",
    )
    max_attempts: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=3,
        server_default="3",
        doc="Maximum total execution attempts permitted before terminal failure.",
    )
    attempt_token: Mapped[uuid.UUID | None] = mapped_column(
        sa.UUID(as_uuid=True),
        nullable=True,
        doc="Unique CAS fencing token generated on each active claim; cleared when not RUNNING.",
    )
    worker_id: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
        doc="Identifier of the worker currently holding the active lease.",
    )
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
        doc="PostgreSQL server timestamp after which an active RUNNING lease is reclaimable.",
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
        doc="Most recent heartbeat timestamp recorded by the owning worker.",
    )
    next_run_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        doc="Earliest PostgreSQL server timestamp at which a queued or waiting job may be claimed.",
    )
    error_code: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        doc="Sanitized canonical failure or cancellation code (never raw stack traces or secrets).",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        doc="Timestamp when the job record was created.",
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        doc="Timestamp when the job record was last modified.",
    )
    started_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
        doc="Timestamp when the first execution attempt claimed this job.",
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
        doc="Timestamp when the job reached a terminal state (succeeded, failed, or cancelled).",
    )

    __table_args__ = (
        sa.ForeignKeyConstraint(
            ["document_id", "workspace_id"],
            ["documents.id", "documents.workspace_id"],
            ondelete="CASCADE",
            name="fk_ingestion_jobs_document_workspace",
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'retry_wait', 'succeeded', 'failed', 'cancelled')",
            name="check_ingestion_job_status_valid",
        ),
        sa.CheckConstraint(
            "attempt_count >= 0 AND max_attempts >= 1 AND attempt_count <= max_attempts",
            name="check_ingestion_job_attempt_bounds",
        ),
        sa.CheckConstraint(
            "error_code IS NULL OR length(trim(error_code)) > 0",
            name="check_ingestion_job_error_code_non_empty",
        ),
        sa.CheckConstraint(
            "(status = 'running' AND attempt_token IS NOT NULL AND worker_id IS NOT NULL AND lease_expires_at IS NOT NULL) "
            "OR (status <> 'running' AND attempt_token IS NULL AND worker_id IS NULL AND lease_expires_at IS NULL)",
            name="check_ingestion_job_running_lease_consistency",
        ),
        sa.Index(
            "uq_ingestion_jobs_active_document",
            "document_id",
            unique=True,
            postgresql_where=sa.text("status IN ('queued', 'running', 'retry_wait')"),
        ),
        sa.Index(
            "ix_ingestion_jobs_claimable",
            "next_run_at",
            "created_at",
            postgresql_where=sa.text("status IN ('queued', 'retry_wait')"),
        ),
        sa.Index(
            "ix_ingestion_jobs_running_lease_expires",
            "lease_expires_at",
            postgresql_where=sa.text("status = 'running'"),
        ),
        sa.Index("ix_ingestion_jobs_workspace_status", "workspace_id", "status", "created_at"),
        sa.Index("ix_ingestion_jobs_document_created", "document_id", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<IngestionJob(id={self.id}, document_id={self.document_id}, "
            f"status='{self.status}', attempt={self.attempt_count}/{self.max_attempts})>"
        )
