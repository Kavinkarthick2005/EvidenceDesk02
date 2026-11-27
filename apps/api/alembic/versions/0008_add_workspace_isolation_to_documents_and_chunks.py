"""Add workspace isolation, composite foreign keys, and indexes to documents, chunks, and embeddings.

Revision ID: 0008_add_workspace_isolation_to_documents_and_chunks
Revises: 0007_create_identity_and_tenancy_tables
Create Date: 2026-11-21
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0008_add_workspace_isolation_to_documents_and_chunks"
down_revision: str | None = "0007_create_identity_and_tenancy_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

DEFAULT_WORKSPACE_ID = "00000000-0000-0000-0000-000000000002"


def upgrade() -> None:
    """Add workspace ownership to documents, chunks, embeddings with composite database-enforced integrity."""
    # Step 1: Add workspace_id columns as nullable for initial migration
    op.add_column("documents", sa.Column("workspace_id", sa.UUID(as_uuid=True), nullable=True))
    op.add_column("documents", sa.Column("created_by_user_id", sa.UUID(as_uuid=True), nullable=True))
    op.add_column("chunks", sa.Column("workspace_id", sa.UUID(as_uuid=True), nullable=True))
    op.add_column("chunk_embeddings", sa.Column("workspace_id", sa.UUID(as_uuid=True), nullable=True))

    # Step 2: Backfill existing records to the Default Workspace
    op.execute(
        f"UPDATE documents SET workspace_id = '{DEFAULT_WORKSPACE_ID}' WHERE workspace_id IS NULL"
    )
    op.execute(
        f"UPDATE chunks SET workspace_id = '{DEFAULT_WORKSPACE_ID}' WHERE workspace_id IS NULL"
    )
    op.execute(
        f"UPDATE chunk_embeddings SET workspace_id = '{DEFAULT_WORKSPACE_ID}' WHERE workspace_id IS NULL"
    )

    # Step 3: Enforce NOT NULL constraints on workspace_id columns
    op.alter_column("documents", "workspace_id", nullable=False)
    op.alter_column("chunks", "workspace_id", nullable=False)
    op.alter_column("chunk_embeddings", "workspace_id", nullable=False)

    # Step 4: Documents constraints & foreign keys
    op.create_foreign_key(
        "fk_documents_workspace_id_workspaces",
        "documents",
        "workspaces",
        ["workspace_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_foreign_key(
        "fk_documents_created_by_user_id_users",
        "documents",
        "users",
        ["created_by_user_id"],
        ["id"],
        ondelete="SET NULL",
    )
    # Composite unique constraint enabling child composite foreign keys
    op.create_unique_constraint(
        "uq_documents_id_workspace",
        "documents",
        ["id", "workspace_id"],
    )

    # Step 5: Chunks constraints & foreign keys
    op.create_foreign_key(
        "fk_chunks_workspace_id_workspaces",
        "chunks",
        "workspaces",
        ["workspace_id"],
        ["id"],
        ondelete="CASCADE",
    )
    # Database-enforced tenant relationship integrity: chunk must match document workspace
    op.create_foreign_key(
        "fk_chunks_document_workspace",
        "chunks",
        "documents",
        ["document_id", "workspace_id"],
        ["id", "workspace_id"],
        ondelete="CASCADE",
    )
    # Composite unique constraint enabling embedding composite foreign keys
    op.create_unique_constraint(
        "uq_chunks_id_workspace",
        "chunks",
        ["id", "workspace_id"],
    )

    # Step 6: Chunk embeddings constraints & foreign keys
    op.create_foreign_key(
        "fk_chunk_embeddings_workspace_id_workspaces",
        "chunk_embeddings",
        "workspaces",
        ["workspace_id"],
        ["id"],
        ondelete="CASCADE",
    )
    # Database-enforced tenant relationship integrity: embedding must match chunk and doc workspace
    op.create_foreign_key(
        "fk_chunk_embeddings_chunk_workspace",
        "chunk_embeddings",
        "chunks",
        ["chunk_id", "workspace_id"],
        ["id", "workspace_id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_chunk_embeddings_document_workspace",
        "chunk_embeddings",
        "documents",
        ["document_id", "workspace_id"],
        ["id", "workspace_id"],
        ondelete="CASCADE",
    )

    # Step 7: Composite indexes for high-performance workspace-scoped retrieval
    op.create_index(
        "ix_documents_workspace_status",
        "documents",
        ["workspace_id", "status"],
    )
    op.create_index(
        "ix_chunks_workspace_doc",
        "chunks",
        ["workspace_id", "document_id"],
    )
    op.create_index(
        "ix_chunk_embeddings_workspace_model",
        "chunk_embeddings",
        ["workspace_id", "model_id", "dimension"],
    )


def downgrade() -> None:
    """Drop composite indexes, foreign keys, constraints, and workspace columns in reverse order."""
    # Drop composite indexes
    op.drop_index("ix_chunk_embeddings_workspace_model", table_name="chunk_embeddings")
    op.drop_index("ix_chunks_workspace_doc", table_name="chunks")
    op.drop_index("ix_documents_workspace_status", table_name="documents")

    # Drop chunk_embeddings foreign keys
    op.drop_constraint("fk_chunk_embeddings_document_workspace", "chunk_embeddings", type_="foreignkey")
    op.drop_constraint("fk_chunk_embeddings_chunk_workspace", "chunk_embeddings", type_="foreignkey")
    op.drop_constraint("fk_chunk_embeddings_workspace_id_workspaces", "chunk_embeddings", type_="foreignkey")

    # Drop chunks constraints and foreign keys
    op.drop_constraint("uq_chunks_id_workspace", "chunks", type_="unique")
    op.drop_constraint("fk_chunks_document_workspace", "chunks", type_="foreignkey")
    op.drop_constraint("fk_chunks_workspace_id_workspaces", "chunks", type_="foreignkey")

    # Drop documents constraints and foreign keys
    op.drop_constraint("uq_documents_id_workspace", "documents", type_="unique")
    op.drop_constraint("fk_documents_created_by_user_id_users", "documents", type_="foreignkey")
    op.drop_constraint("fk_documents_workspace_id_workspaces", "documents", type_="foreignkey")

    # Drop columns
    op.drop_column("chunk_embeddings", "workspace_id")
    op.drop_column("chunks", "workspace_id")
    op.drop_column("documents", "created_by_user_id")
    op.drop_column("documents", "workspace_id")
