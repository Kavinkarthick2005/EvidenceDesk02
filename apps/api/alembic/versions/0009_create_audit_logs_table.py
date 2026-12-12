"""Create audit_logs table and add api_keys.replaced_by_key_id for atomic rotation tracking.

Revision ID: 0009_create_audit_logs_table
Revises: 0008_add_workspace_isolation_to_documents_and_chunks
Create Date: 2026-12-12
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0009_create_audit_logs_table"
down_revision: str | None = "0008_add_workspace_isolation_to_documents_and_chunks"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create audit_logs table with indexes and add replaced_by_key_id to api_keys."""
    op.create_table(
        "audit_logs",
        sa.Column("id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("workspace_id", sa.UUID(as_uuid=True), nullable=True),
        sa.Column("actor_user_id", sa.UUID(as_uuid=True), nullable=True),
        sa.Column("actor_api_key_id", sa.UUID(as_uuid=True), nullable=True),
        sa.Column("action", sa.String(length=64), nullable=False),
        sa.Column("target_type", sa.String(length=64), nullable=False),
        sa.Column("target_id", sa.String(length=128), nullable=True),
        sa.Column("outcome", sa.String(length=16), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=True),
        sa.Column(
            "details",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
            server_default="{}",
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="SET NULL", name="fk_audit_logs_workspace_id_workspaces"),
        sa.ForeignKeyConstraint(["actor_user_id"], ["users.id"], ondelete="SET NULL", name="fk_audit_logs_actor_user_id_users"),
        sa.ForeignKeyConstraint(["actor_api_key_id"], ["api_keys.id"], ondelete="SET NULL", name="fk_audit_logs_actor_api_key_id_api_keys"),
        sa.PrimaryKeyConstraint("id", name="pk_audit_logs"),
        sa.CheckConstraint("outcome IN ('success', 'denied')", name="check_audit_log_outcome_valid"),
    )
    op.create_index("ix_audit_logs_workspace_id", "audit_logs", ["workspace_id"])
    op.create_index("ix_audit_logs_actor_user_id", "audit_logs", ["actor_user_id"])
    op.create_index("ix_audit_logs_actor_api_key_id", "audit_logs", ["actor_api_key_id"])
    op.create_index("ix_audit_logs_action", "audit_logs", ["action"])
    op.create_index("ix_audit_logs_request_id", "audit_logs", ["request_id"])
    op.create_index("ix_audit_logs_created_at", "audit_logs", ["created_at"])
    op.create_index("ix_audit_logs_workspace_created", "audit_logs", ["workspace_id", "created_at"])
    op.create_index("ix_audit_logs_actor_created", "audit_logs", ["actor_user_id", "created_at"])
    op.create_index("ix_audit_logs_action_created", "audit_logs", ["action", "created_at"])

    op.add_column("api_keys", sa.Column("replaced_by_key_id", sa.UUID(as_uuid=True), nullable=True))
    op.create_foreign_key(
        "fk_api_keys_replaced_by_key_id_api_keys",
        "api_keys",
        "api_keys",
        ["replaced_by_key_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    """Drop replaced_by_key_id and audit_logs table cleanly."""
    op.drop_constraint("fk_api_keys_replaced_by_key_id_api_keys", "api_keys", type_="foreignkey")
    op.drop_column("api_keys", "replaced_by_key_id")

    op.drop_index("ix_audit_logs_action_created", table_name="audit_logs")
    op.drop_index("ix_audit_logs_actor_created", table_name="audit_logs")
    op.drop_index("ix_audit_logs_workspace_created", table_name="audit_logs")
    op.drop_index("ix_audit_logs_created_at", table_name="audit_logs")
    op.drop_index("ix_audit_logs_request_id", table_name="audit_logs")
    op.drop_index("ix_audit_logs_action", table_name="audit_logs")
    op.drop_index("ix_audit_logs_actor_api_key_id", table_name="audit_logs")
    op.drop_index("ix_audit_logs_actor_user_id", table_name="audit_logs")
    op.drop_index("ix_audit_logs_workspace_id", table_name="audit_logs")
    op.drop_table("audit_logs")
