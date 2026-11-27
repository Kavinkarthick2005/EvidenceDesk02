"""Add full-text search tsvector generated column and GIN index to chunks table.

Revision ID: 0006_add_chunks_full_text_search
Revises: 0005_create_evaluation_tables
Create Date: 2026-10-26
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0006_add_chunks_full_text_search"
down_revision: str | None = "0005_create_evaluation_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add PostgreSQL full-text search generated column and GIN index to chunks."""
    bind = op.get_bind()
    dialect = bind.dialect.name

    if dialect == "postgresql":
        # 1. Add generated tsvector column for English full-text search.
        # Uses PostgreSQL 12+ GENERATED ALWAYS AS ... STORED syntax.
        # Automatically indexes all existing rows and stays synchronized on insert/update.
        op.execute(
            "ALTER TABLE chunks ADD COLUMN tsv tsvector "
            "GENERATED ALWAYS AS (to_tsvector('english', text)) STORED"
        )
        # 2. Create GIN index on chunks.tsv for fast inverted index matching
        op.execute(
            "CREATE INDEX ix_chunks_tsv ON chunks USING gin(tsv)"
        )
    else:
        # Compatibility fallback for SQLite / test dialects
        op.add_column("chunks", sa.Column("tsv", sa.Text(), nullable=True))


def downgrade() -> None:
    """Remove GIN index and tsvector column from chunks table."""
    bind = op.get_bind()
    dialect = bind.dialect.name

    if dialect == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_chunks_tsv")
        op.execute("ALTER TABLE chunks DROP COLUMN IF EXISTS tsv")
    else:
        op.drop_column("chunks", "tsv")
