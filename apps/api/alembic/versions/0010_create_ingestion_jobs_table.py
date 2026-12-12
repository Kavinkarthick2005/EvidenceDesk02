"""Create durable PostgreSQL ingestion_jobs queue table with tenant FKs, fencing constraints, and partial indexes.

Revision ID: 0010_create_ingestion_jobs_table
Revises: 0009_create_audit_logs_table
Create Date: 2026-12-12
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0010_create_ingestion_jobs_table"
down_revision: str | None = "0009_create_audit_logs_table"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create ingestion_jobs table, tenant composite FKs, invariants, and partial queue indexes."""
    op.create_table(
        "ingestion_jobs",
        sa.Column("id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("workspace_id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="queued"),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("attempt_token", sa.UUID(as_uuid=True), nullable=True),
        sa.Column("worker_id", sa.String(length=128), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("next_run_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_ingestion_jobs"),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            ondelete="CASCADE",
            name="fk_ingestion_jobs_workspace_id_workspaces",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="CASCADE",
            name="fk_ingestion_jobs_document_id_documents",
        ),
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
    )

    op.create_index(
        "uq_ingestion_jobs_active_document",
        "ingestion_jobs",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running', 'retry_wait')"),
    )
    op.create_index(
        "ix_ingestion_jobs_claimable",
        "ingestion_jobs",
        ["next_run_at", "created_at"],
        postgresql_where=sa.text("status IN ('queued', 'retry_wait')"),
    )
    op.create_index(
        "ix_ingestion_jobs_running_lease_expires",
        "ingestion_jobs",
        ["lease_expires_at"],
        postgresql_where=sa.text("status = 'running'"),
    )
    op.create_index(
        "ix_ingestion_jobs_workspace_status",
        "ingestion_jobs",
        ["workspace_id", "status", "created_at"],
    )
    op.create_index(
        "ix_ingestion_jobs_document_created",
        "ingestion_jobs",
        ["document_id", "created_at"],
    )


def downgrade() -> None:
    """Drop ingestion_jobs partial/standard indexes and table cleanly."""
    op.drop_index("ix_ingestion_jobs_document_created", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_workspace_status", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_running_lease_expires", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_claimable", table_name="ingestion_jobs")
    op.drop_index("uq_ingestion_jobs_active_document", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
