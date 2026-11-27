"""Create evaluation_runs and evaluation_results tables.

Revision ID: 0005_create_evaluation_tables
Revises: 0004_create_embeddings_table
Create Date: 2026-10-26
"""

from typing import Sequence, Union

from alembic import op
from sqlalchemy.dialects import postgresql
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0005_create_evaluation_tables"
down_revision: Union[str, None] = "0004_create_embeddings_table"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create evaluation_runs and evaluation_results tables, foreign keys, and indexes."""
    # 1. Create evaluation_runs table
    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("dataset_id", sa.String(length=100), nullable=False),
        sa.Column("dataset_version", sa.String(length=50), nullable=True),
        sa.Column("split", sa.String(length=20), nullable=False),
        sa.Column("mode", sa.String(length=50), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="completed"),
        sa.Column("schema_version", sa.String(length=20), nullable=False, server_default="1.0.0"),
        sa.Column(
            "configuration",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "provider_info",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "summary",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "retrieval_metrics",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "generation_metrics",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "failures",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
            server_default="[]",
        ),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_evaluation_runs"),
    )
    op.create_index("ix_evaluation_runs_dataset_id", "evaluation_runs", ["dataset_id"], unique=False)
    op.create_index("ix_evaluation_runs_split", "evaluation_runs", ["split"], unique=False)
    op.create_index("ix_evaluation_runs_mode", "evaluation_runs", ["mode"], unique=False)
    op.create_index("ix_evaluation_runs_status", "evaluation_runs", ["status"], unique=False)
    op.create_index("ix_evaluation_runs_created_at", "evaluation_runs", ["created_at"], unique=False)

    # 2. Create evaluation_results table
    op.create_table(
        "evaluation_results",
        sa.Column("id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("run_id", sa.UUID(as_uuid=True), nullable=False),
        sa.Column("case_id", sa.String(length=100), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answerable", sa.Boolean(), nullable=False),
        sa.Column("split", sa.String(length=20), nullable=True),
        sa.Column("retrieval_hit", sa.Boolean(), nullable=True),
        sa.Column("first_relevant_rank", sa.Integer(), nullable=True),
        sa.Column("first_relevant_score", sa.Float(), nullable=True),
        sa.Column("retrieval_verdict", sa.String(length=50), nullable=True),
        sa.Column("is_abstained", sa.Boolean(), nullable=True),
        sa.Column("abstention_reason", sa.String(length=100), nullable=True),
        sa.Column("abstention_verdict", sa.String(length=50), nullable=True),
        sa.Column("has_citations", sa.Boolean(), nullable=True),
        sa.Column("is_valid_citations", sa.Boolean(), nullable=True),
        sa.Column("claim_support_rate", sa.Float(), nullable=True),
        sa.Column("constraint_compliance", sa.Boolean(), nullable=True),
        sa.Column("retrieval_failed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("latency_seconds", sa.Float(), nullable=True),
        sa.Column(
            "retrieval_case_payload",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "generation_case_payload",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_evaluation_results"),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["evaluation_runs.id"],
            name="fk_evaluation_results_run_id_evaluation_runs",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "run_id",
            "case_id",
            name="uq_evaluation_results_run_case",
        ),
    )
    op.create_index("ix_evaluation_results_run_id", "evaluation_results", ["run_id"], unique=False)
    op.create_index("ix_evaluation_results_case_id", "evaluation_results", ["case_id"], unique=False)
    op.create_index("ix_evaluation_results_answerable", "evaluation_results", ["answerable"], unique=False)


def downgrade() -> None:
    """Drop evaluation_results and evaluation_runs tables and constraints."""
    op.drop_index("ix_evaluation_results_answerable", table_name="evaluation_results")
    op.drop_index("ix_evaluation_results_case_id", table_name="evaluation_results")
    op.drop_index("ix_evaluation_results_run_id", table_name="evaluation_results")
    op.drop_table("evaluation_results")

    op.drop_index("ix_evaluation_runs_created_at", table_name="evaluation_runs")
    op.drop_index("ix_evaluation_runs_status", table_name="evaluation_runs")
    op.drop_index("ix_evaluation_runs_mode", table_name="evaluation_runs")
    op.drop_index("ix_evaluation_runs_split", table_name="evaluation_runs")
    op.drop_index("ix_evaluation_runs_dataset_id", table_name="evaluation_runs")
    op.drop_table("evaluation_runs")
