"""Evaluation persistence models for EvidenceDesk runs and results."""

from datetime import datetime
from enum import StrEnum
from typing import Any
import uuid

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class EvaluationRunStatus(StrEnum):
    """Lifecycle and execution outcome states for an evaluation run."""

    COMPLETED = "completed"
    FAILED = "failed"


class EvaluationRun(Base):
    """Represents a persisted evaluation run execution and its aggregate report."""

    __tablename__ = "evaluation_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Primary UUID identifier for the evaluation run.",
    )
    dataset_id: Mapped[str] = mapped_column(
        sa.String(100),
        nullable=False,
        index=True,
        doc="Identifier of the evaluated dataset.",
    )
    dataset_version: Mapped[str | None] = mapped_column(
        sa.String(50),
        nullable=True,
        doc="Semantic version of the evaluated dataset.",
    )
    split: Mapped[str] = mapped_column(
        sa.String(20),
        nullable=False,
        index=True,
        doc="Dataset partition evaluated ('dev', 'test', or 'full').",
    )
    mode: Mapped[str] = mapped_column(
        sa.String(50),
        nullable=False,
        index=True,
        doc="Execution workflow mode ('retrieval_only', 'direct_generation', 'end_to_end_qa', 'full').",
    )
    status: Mapped[EvaluationRunStatus] = mapped_column(
        sa.Enum(
            EvaluationRunStatus,
            native_enum=False,
            length=32,
            create_constraint=False,
            values_callable=lambda obj: [e.value for e in obj],
        ),
        nullable=False,
        default=EvaluationRunStatus.COMPLETED,
        index=True,
        doc="Current status of the evaluation run.",
    )
    schema_version: Mapped[str] = mapped_column(
        sa.String(20),
        nullable=False,
        default="1.0.0",
        doc="Report schema version.",
    )
    configuration: Mapped[dict[str, Any]] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=False,
        doc="Serialized EvaluationRunConfig parameters.",
    )
    provider_info: Mapped[dict[str, Any]] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=False,
        doc="Active model provider identity and live runtime flag.",
    )
    summary: Mapped[dict[str, Any]] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=False,
        doc="High-level metrics summary snapshot.",
    )
    retrieval_metrics: Mapped[dict[str, Any] | None] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=True,
        doc="Detailed aggregated retrieval metrics, if retrieval was evaluated.",
    )
    generation_metrics: Mapped[dict[str, Any] | None] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=True,
        doc="Detailed aggregated generation metrics, if generation was evaluated.",
    )
    failures: Mapped[list[dict[str, Any]]] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=False,
        default=list,
        doc="Case execution errors and diagnostic messages.",
    )
    duration_seconds: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
        doc="Total execution wall-clock time in seconds.",
    )
    error_message: Mapped[str | None] = mapped_column(
        sa.Text,
        nullable=True,
        doc="Top-level failure error message if status is FAILED.",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
        index=True,
        doc="Timezone-aware timestamp recording when the run record was created.",
    )

    # Relationships
    results: Mapped[list["EvaluationResult"]] = relationship(
        "EvaluationResult",
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="EvaluationResult.case_id",
        doc="Per-case evaluation results associated with this run.",
    )


class EvaluationResult(Base):
    """Represents a per-case evaluation record linked to an evaluation run."""

    __tablename__ = "evaluation_results"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        doc="Primary UUID identifier for the case evaluation result.",
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        sa.UUID(as_uuid=True),
        sa.ForeignKey(
            "evaluation_runs.id",
            ondelete="CASCADE",
            name="fk_evaluation_results_run_id_evaluation_runs",
        ),
        nullable=False,
        index=True,
        doc="Foreign key to the parent EvaluationRun.",
    )
    case_id: Mapped[str] = mapped_column(
        sa.String(100),
        nullable=False,
        index=True,
        doc="Evaluation case identifier (e.g., 'eval-001').",
    )
    question: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        doc="Question text evaluated.",
    )
    answerable: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        index=True,
        doc="Ground-truth answerability label.",
    )
    split: Mapped[str | None] = mapped_column(
        sa.String(20),
        nullable=True,
        doc="Dataset partition ('dev' or 'test').",
    )

    # Retrieval diagnostics
    retrieval_hit: Mapped[bool | None] = mapped_column(
        sa.Boolean,
        nullable=True,
        doc="True if first relevant chunk was found within top-k.",
    )
    first_relevant_rank: Mapped[int | None] = mapped_column(
        sa.Integer,
        nullable=True,
        doc="1-based rank of the first relevant candidate chunk, or None.",
    )
    first_relevant_score: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
        doc="Cosine similarity score of the first relevant chunk.",
    )
    retrieval_verdict: Mapped[str | None] = mapped_column(
        sa.String(50),
        nullable=True,
        doc="Retrieval verdict: 'hit', 'miss', 'correct_reject', 'false_accept'.",
    )

    # Generation & Abstention diagnostics
    is_abstained: Mapped[bool | None] = mapped_column(
        sa.Boolean,
        nullable=True,
        doc="True if the response abstained from answering.",
    )
    abstention_reason: Mapped[str | None] = mapped_column(
        sa.String(100),
        nullable=True,
        doc="Reported abstention reason code.",
    )
    abstention_verdict: Mapped[str | None] = mapped_column(
        sa.String(50),
        nullable=True,
        doc="Abstention verdict: 'true_positive', 'false_positive', 'true_negative', 'false_negative'.",
    )

    # Citation & Grounding diagnostics
    has_citations: Mapped[bool | None] = mapped_column(
        sa.Boolean,
        nullable=True,
        doc="True if at least one citation was present.",
    )
    is_valid_citations: Mapped[bool | None] = mapped_column(
        sa.Boolean,
        nullable=True,
        doc="True if all citations adhere to syntax and reference valid context.",
    )
    claim_support_rate: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
        doc="Fraction of reference claims heuristically supported.",
    )
    constraint_compliance: Mapped[bool | None] = mapped_column(
        sa.Boolean,
        nullable=True,
        doc="True if negative forbidden constraints were respected.",
    )
    retrieval_failed: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=False,
        doc="True if an answerable query retrieved 0 candidates (decoupled retrieval miss).",
    )
    latency_seconds: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
        doc="Observed case execution latency in seconds.",
    )

    # Full payloads
    retrieval_case_payload: Mapped[dict[str, Any] | None] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=True,
        doc="Complete RetrievalCaseEvaluation payload.",
    )
    generation_case_payload: Mapped[dict[str, Any] | None] = mapped_column(
        sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
        nullable=True,
        doc="Complete GenerationCaseEvaluation payload.",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
        doc="Creation timestamp.",
    )

    # Relationships
    run: Mapped["EvaluationRun"] = relationship(
        "EvaluationRun",
        back_populates="results",
    )

    __table_args__ = (
        sa.UniqueConstraint(
            "run_id",
            "case_id",
            name="uq_evaluation_results_run_case",
        ),
    )
