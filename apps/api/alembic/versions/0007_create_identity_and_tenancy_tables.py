"""Create users, workspaces, workspace_memberships, and api_keys tables.

Revision ID: 0007_create_identity_and_tenancy_tables
Revises: 0006_add_chunks_full_text_search
Create Date: 2026-11-21
"""

from collections.abc import Sequence
from datetime import datetime, timezone
import uuid

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0007_create_identity_and_tenancy_tables"
down_revision: str | None = "0006_add_chunks_full_text_search"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

DEFAULT_SYSTEM_USER_ID = "00000000-0000-0000-0000-000000000001"
DEFAULT_WORKSPACE_ID = "00000000-0000-0000-0000-000000000002"
DEFAULT_MEMBERSHIP_ID = "00000000-0000-0000-0000-000000000003"


def upgrade() -> None:
    """Create identity and workspace tenancy tables, constraints, indexes, and seed default records."""
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"
    bool_true = sa.text("true") if is_pg else sa.text("1")
    bool_false = sa.text("false") if is_pg else sa.text("0")

    # 0. Expand alembic_version.version_num length if necessary to support descriptive revision IDs
    if is_pg:
        op.alter_column(
            "alembic_version",
            "version_num",
            type_=sa.String(length=128),
            existing_type=sa.String(length=32),
        )

    # 1. Create users table
    op.create_table(
        "users",
        sa.Column("id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=True),
        sa.Column("display_name", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=bool_true),
        sa.Column("is_superuser", sa.Boolean(), nullable=False, server_default=bool_false),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_users"),
        sa.UniqueConstraint("email", name="uq_users_email"),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)
    op.create_index("ix_users_is_active", "users", ["is_active"])

    # 2. Create workspaces table
    op.create_table(
        "workspaces",
        sa.Column("id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("slug", sa.String(length=100), nullable=False),
        sa.Column("created_by_user_id", sa.UUID(as_uuid=True), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=bool_true),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["created_by_user_id"],
            ["users.id"],
            ondelete="SET NULL",
            name="fk_workspaces_created_by_user_id_users",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_workspaces"),
        sa.UniqueConstraint("slug", name="uq_workspaces_slug"),
    )
    op.create_index("ix_workspaces_slug", "workspaces", ["slug"], unique=True)
    op.create_index("ix_workspaces_is_active", "workspaces", ["is_active"])

    # 3. Create workspace_memberships table
    op.create_table(
        "workspace_memberships",
        sa.Column("id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("workspace_id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False, server_default="member"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=bool_true),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            ondelete="CASCADE",
            name="fk_memberships_workspace_id_workspaces",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            ondelete="CASCADE",
            name="fk_memberships_user_id_users",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_workspace_memberships"),
        sa.UniqueConstraint("workspace_id", "user_id", name="uq_memberships_workspace_user"),
        sa.CheckConstraint(
            "role IN ('owner', 'admin', 'member', 'viewer')",
            name="check_membership_role_valid",
        ),
    )
    op.create_index("ix_workspace_memberships_workspace_id", "workspace_memberships", ["workspace_id"])
    op.create_index("ix_workspace_memberships_user_id", "workspace_memberships", ["user_id"])
    op.create_index("ix_workspace_memberships_is_active", "workspace_memberships", ["is_active"])

    # 4. Create api_keys table
    op.create_table(
        "api_keys",
        sa.Column("id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("key_prefix", sa.String(length=16), nullable=False),
        sa.Column("hashed_secret", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("user_id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("workspace_id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "scopes",
            sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
            nullable=False,
            server_default='["documents:read", "documents:write", "qa:answer"]',
        ),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=bool_true),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            ondelete="CASCADE",
            name="fk_api_keys_user_id_users",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            ondelete="CASCADE",
            name="fk_api_keys_workspace_id_workspaces",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "user_id"],
            ["workspace_memberships.workspace_id", "workspace_memberships.user_id"],
            ondelete="CASCADE",
            name="fk_api_keys_workspace_user_membership",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_api_keys"),
        sa.UniqueConstraint("hashed_secret", name="uq_api_keys_hashed_secret"),
    )
    op.create_index("ix_api_keys_key_prefix", "api_keys", ["key_prefix"])
    op.create_index("ix_api_keys_hashed_secret", "api_keys", ["hashed_secret"], unique=True)
    op.create_index("ix_api_keys_user_id", "api_keys", ["user_id"])
    op.create_index("ix_api_keys_workspace_id", "api_keys", ["workspace_id"])
    op.create_index("ix_api_keys_is_active", "api_keys", ["is_active"])

    # 5. Seed default System User, Default Workspace, and Owner Membership
    users_table = sa.table(
        "users",
        sa.column("id", sa.UUID),
        sa.column("email", sa.String),
        sa.column("display_name", sa.String),
        sa.column("is_active", sa.Boolean),
        sa.column("is_superuser", sa.Boolean),
        sa.column("created_at", sa.DateTime),
        sa.column("updated_at", sa.DateTime),
    )
    workspaces_table = sa.table(
        "workspaces",
        sa.column("id", sa.UUID),
        sa.column("name", sa.String),
        sa.column("slug", sa.String),
        sa.column("created_by_user_id", sa.UUID),
        sa.column("is_active", sa.Boolean),
        sa.column("created_at", sa.DateTime),
        sa.column("updated_at", sa.DateTime),
    )
    memberships_table = sa.table(
        "workspace_memberships",
        sa.column("id", sa.UUID),
        sa.column("workspace_id", sa.UUID),
        sa.column("user_id", sa.UUID),
        sa.column("role", sa.String),
        sa.column("is_active", sa.Boolean),
        sa.column("created_at", sa.DateTime),
        sa.column("updated_at", sa.DateTime),
    )

    now = datetime.now(timezone.utc)
    op.bulk_insert(
        users_table,
        [
            {
                "id": uuid.UUID(DEFAULT_SYSTEM_USER_ID),
                "email": "system@evidencedesk.internal",
                "display_name": "System Administrator",
                "is_active": True,
                "is_superuser": True,
                "created_at": now,
                "updated_at": now,
            }
        ],
    )
    op.bulk_insert(
        workspaces_table,
        [
            {
                "id": uuid.UUID(DEFAULT_WORKSPACE_ID),
                "name": "Default Workspace",
                "slug": "default",
                "created_by_user_id": uuid.UUID(DEFAULT_SYSTEM_USER_ID),
                "is_active": True,
                "created_at": now,
                "updated_at": now,
            }
        ],
    )
    op.bulk_insert(
        memberships_table,
        [
            {
                "id": uuid.UUID(DEFAULT_MEMBERSHIP_ID),
                "workspace_id": uuid.UUID(DEFAULT_WORKSPACE_ID),
                "user_id": uuid.UUID(DEFAULT_SYSTEM_USER_ID),
                "role": "owner",
                "is_active": True,
                "created_at": now,
                "updated_at": now,
            }
        ],
    )


def downgrade() -> None:
    """Drop identity and workspace tenancy tables in reverse order."""
    op.drop_table("api_keys")
    op.drop_table("workspace_memberships")
    op.drop_table("workspaces")
    op.drop_table("users")
