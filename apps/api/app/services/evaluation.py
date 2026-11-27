"""Evaluation application service for EvidenceDesk.

Coordinates evaluation execution via EvaluationRunner and transactional persistence
of evaluation runs and case-level results in PostgreSQL.
"""

from collections.abc import Sequence
from datetime import datetime, timezone
import logging
from typing import Any
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.evaluation.generation import (
    GenerationCaseEvaluation,
    GenerationEvaluationMetrics,
    GenerationEvaluationReport,
)
from app.evaluation.retrieval import (
    RetrievalCaseEvaluation,
    RetrievalEvaluationMetrics,
    RetrievalEvaluationReport,
)
from app.evaluation.runner import (
    EvaluationRunConfig,
    EvaluationRunReport,
    EvaluationRunner,
    LiveModelEvaluationNotPermittedError,
)
from app.models.evaluation import EvaluationResult, EvaluationRun, EvaluationRunStatus
from app.schemas.evaluation import (
    EvaluationCase,
    EvaluationDataset,
    EvaluationRunListItem,
    EvaluationRunListResponse,
)
from app.schemas.retrieval import RetrievedChunk
from app.services.exceptions import (
    EvaluationPersistenceError,
    EvaluationRunNotFoundError,
    EvaluationServiceError,
)

logger = logging.getLogger(__name__)


class EvaluationService:
    """Orchestrates evaluation runs and manages persistence of runs and case results."""

    def __init__(
        self,
        db: Session,
        retrieval_service: Any | None = None,
        qa_service: Any | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.retrieval_service = retrieval_service
        self.qa_service = qa_service
        self.settings = settings or get_settings()

    def execute_and_persist_run(
        self,
        config: EvaluationRunConfig,
        dataset: EvaluationDataset | None = None,
        cases: Sequence[EvaluationCase] | None = None,
        cases_with_candidates: Sequence[tuple[EvaluationCase | dict[str, Any], Sequence[RetrievedChunk]]] | None = None,
    ) -> EvaluationRunReport:
        """Execute an evaluation run via EvaluationRunner and transactionally persist it.

        Args:
            config: Execution parameters.
            dataset: Optional pre-loaded evaluation dataset.
            cases: Optional explicit case list.
            cases_with_candidates: Optional candidate fixtures.

        Returns:
            Validated EvaluationRunReport.

        Raises:
            LiveModelEvaluationNotPermittedError: If live model requested without authorization.
            EvaluationPersistenceError: If database persistence fails.
            EvaluationServiceError: If runner execution fails.
        """
        # 1. Enforce live model authorization safety
        is_live_embedding = config.embedding_provider in ("sentence_transformers", "sentence-transformers")
        is_live_generation = config.generation_provider == "ollama"
        is_live_reranker = (
            config.rerank
            and config.reranker_provider in ("sentence_transformers", "sentence-transformers")
        )
        if (is_live_embedding or is_live_generation or is_live_reranker) and not config.allow_live_models:
            raise LiveModelEvaluationNotPermittedError(
                "Live model evaluation requested but allow_live_models=False. "
                "Explicit opt-in is required."
            )

        # 2. Instantiate and execute the existing EvaluationRunner
        runner = EvaluationRunner(
            config=config,
            dataset=dataset,
            retrieval_service=self.retrieval_service,
            qa_service=self.qa_service,
            settings=self.settings,
        )

        try:
            report = runner.run(
                dataset=dataset,
                cases=cases,
                cases_with_candidates=cases_with_candidates,
            )
        except Exception as exc:
            logger.error("Evaluation execution failed: %s", exc, exc_info=True)
            # Transactionally do not commit any partial state
            self.db.rollback()
            raise

        # 3. Transactionally persist EvaluationRun and EvaluationResult records
        try:
            run_uuid = uuid.UUID(report.run_id)

            # Map metrics to dict payloads
            retrieval_metrics_payload: dict[str, Any] | None = None
            if report.retrieval_report is not None:
                retrieval_metrics_payload = report.retrieval_report.metrics.model_dump(mode="json")

            generation_metrics_payload: dict[str, Any] | None = None
            if report.generation_report is not None:
                generation_metrics_payload = report.generation_report.metrics.model_dump(mode="json")

            db_run = EvaluationRun(
                id=run_uuid,
                dataset_id=report.dataset_id,
                dataset_version=report.dataset_version,
                split=report.split,
                mode=report.mode,
                status=EvaluationRunStatus.COMPLETED,
                schema_version=report.schema_version,
                configuration=report.configuration.model_dump(mode="json"),
                provider_info=report.provider_info.model_dump(mode="json"),
                summary=report.summary.model_dump(mode="json"),
                retrieval_metrics=retrieval_metrics_payload,
                generation_metrics=generation_metrics_payload,
                failures=[f.model_dump(mode="json") for f in report.failures],
                duration_seconds=report.duration_seconds,
                error_message=None,
            )
            self.db.add(db_run)

            # Map per-case results
            retrieval_case_map: dict[str, RetrievalCaseEvaluation] = {}
            if report.retrieval_report is not None:
                for c in report.retrieval_report.case_evaluations:
                    retrieval_case_map[c.case_id] = c

            generation_case_map: dict[str, GenerationCaseEvaluation] = {}
            if report.generation_report is not None:
                for c in report.generation_report.case_evaluations:
                    generation_case_map[c.case_id] = c

            all_case_ids = sorted(set(retrieval_case_map.keys()) | set(generation_case_map.keys()))

            for case_id in all_case_ids:
                r_case = retrieval_case_map.get(case_id)
                g_case = generation_case_map.get(case_id)

                question = (
                    r_case.query
                    if r_case
                    else (g_case.query if g_case else "")
                )
                answerable = (
                    r_case.answerable
                    if r_case
                    else (g_case.answerable if g_case else True)
                )
                split = (
                    r_case.split
                    if r_case
                    else (g_case.split if g_case else None)
                )

                retrieval_hit: bool | None = None
                retrieval_verdict: str | None = None
                if r_case:
                    retrieval_hit = r_case.first_relevant_rank is not None
                    if r_case.answerable:
                        retrieval_verdict = "hit" if r_case.first_relevant_rank is not None else "miss"
                    else:
                        retrieval_verdict = "false_accept" if r_case.is_false_accept else "correct_reject"
                first_rel_rank = r_case.first_relevant_rank if r_case else None
                first_rel_score = r_case.first_relevant_score if r_case else None

                is_abstained = g_case.is_abstained if g_case else None
                abstention_reason = g_case.abstention_reason if g_case else None
                abstention_verdict = g_case.abstention_verdict if g_case else None
                has_citations = g_case.has_citations if g_case else None
                is_valid_citations = g_case.is_valid_citations if g_case else None
                claim_support_rate: float | None = None
                if g_case and g_case.claim_evaluations:
                    supp_count = sum(1 for cl in g_case.claim_evaluations if cl.heuristic_supported)
                    claim_support_rate = supp_count / len(g_case.claim_evaluations)

                constraint_compliance: bool | None = None
                if g_case and g_case.forbidden_claims_checked:
                    constraint_compliance = not g_case.has_forbidden_violation

                retrieval_failed = g_case.retrieval_failed if g_case else False
                latency_sec = g_case.latency_seconds if g_case else None

                r_payload = r_case.model_dump(mode="json") if r_case else None
                g_payload = g_case.model_dump(mode="json") if g_case else None

                db_result = EvaluationResult(
                    id=uuid.uuid4(),
                    run_id=run_uuid,
                    case_id=case_id,
                    question=question,
                    answerable=answerable,
                    split=split,
                    retrieval_hit=retrieval_hit,
                    first_relevant_rank=first_rel_rank,
                    first_relevant_score=first_rel_score,
                    retrieval_verdict=retrieval_verdict,
                    is_abstained=is_abstained,
                    abstention_reason=abstention_reason,
                    abstention_verdict=abstention_verdict,
                    has_citations=has_citations,
                    is_valid_citations=is_valid_citations,
                    claim_support_rate=claim_support_rate,
                    constraint_compliance=constraint_compliance,
                    retrieval_failed=retrieval_failed,
                    latency_seconds=latency_sec,
                    retrieval_case_payload=r_payload,
                    generation_case_payload=g_payload,
                )
                self.db.add(db_result)

            self.db.commit()
            logger.info("Persisted evaluation run %s with %d case results", report.run_id, len(all_case_ids))
            return report

        except Exception as exc:
            self.db.rollback()
            logger.error("Failed to persist evaluation run: %s", exc, exc_info=True)
            raise EvaluationPersistenceError(f"Database persistence failed: {exc}") from exc

    def get_run(self, run_id: uuid.UUID) -> EvaluationRun | None:
        """Fetch an EvaluationRun by UUID."""
        return self.db.query(EvaluationRun).filter(EvaluationRun.id == run_id).one_or_none()

    def get_run_report(self, run_id: uuid.UUID) -> EvaluationRunReport | None:
        """Reconstruct the complete EvaluationRunReport from persisted records."""
        run = self.get_run(run_id)
        if run is None:
            return None

        retrieval_report = None
        if run.retrieval_metrics is not None:
            r_cases = []
            for res in run.results:
                if res.retrieval_case_payload:
                    r_cases.append(RetrievalCaseEvaluation.model_validate(res.retrieval_case_payload))

            retrieval_report = RetrievalEvaluationReport(
                dataset_id=run.dataset_id,
                split=run.split,
                metrics=RetrievalEvaluationMetrics.model_validate(run.retrieval_metrics),
                case_evaluations=r_cases,
            )

        generation_report = None
        if run.generation_metrics is not None:
            g_cases = []
            for res in run.results:
                if res.generation_case_payload:
                    g_cases.append(GenerationCaseEvaluation.model_validate(res.generation_case_payload))

            generation_report = GenerationEvaluationReport(
                dataset_id=run.dataset_id,
                split=run.split,
                mode=run.mode if run.mode != "full" else "end_to_end_qa",
                model_id=run.provider_info.get("generation_model"),
                metrics=GenerationEvaluationMetrics.model_validate(run.generation_metrics),
                case_evaluations=g_cases,
            )

        return EvaluationRunReport(
            schema_version=run.schema_version,
            run_id=str(run.id),
            timestamp=run.created_at.isoformat() if run.created_at else datetime.now(timezone.utc).isoformat(),
            dataset_id=run.dataset_id,
            dataset_version=run.dataset_version,
            split=run.split,
            mode=run.mode,
            configuration=EvaluationRunConfig.model_validate(run.configuration),
            provider_info=run.provider_info,
            summary=run.summary,
            retrieval_report=retrieval_report,
            generation_report=generation_report,
            failures=run.failures,
            duration_seconds=run.duration_seconds,
        )

    def list_runs(
        self,
        skip: int = 0,
        limit: int = 50,
        dataset_id: str | None = None,
        split: str | None = None,
        mode: str | None = None,
        status: str | None = None,
    ) -> tuple[list[EvaluationRunListItem], int]:
        """List persisted runs with pagination and filters."""
        query = self.db.query(EvaluationRun)

        if dataset_id:
            query = query.filter(EvaluationRun.dataset_id == dataset_id)
        if split:
            query = query.filter(EvaluationRun.split == split)
        if mode:
            query = query.filter(EvaluationRun.mode == mode)
        if status:
            query = query.filter(EvaluationRun.status == status)

        total = query.count()
        runs = (
            query.order_by(EvaluationRun.created_at.desc(), EvaluationRun.id.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )

        items = [
            EvaluationRunListItem(
                run_id=r.id,
                dataset_id=r.dataset_id,
                dataset_version=r.dataset_version,
                split=r.split,
                mode=r.mode,
                status=r.status.value if hasattr(r.status, "value") else str(r.status),
                created_at=r.created_at,
                duration_seconds=r.duration_seconds,
                summary=r.summary,
                provider_info=r.provider_info,
                error_message=r.error_message,
            )
            for r in runs
        ]

        return items, total

    def delete_run(self, run_id: uuid.UUID) -> bool:
        """Delete an EvaluationRun record by UUID (cascades to results)."""
        run = self.get_run(run_id)
        if run is None:
            return False
        self.db.delete(run)
        self.db.commit()
        return True
