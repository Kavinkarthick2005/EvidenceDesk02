"""PostgreSQL durable ingestion job queue service with SELECT FOR UPDATE SKIP LOCKED and CAS fencing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import logging
import re
from typing import Any
import uuid

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.core.metrics import metrics_registry

from app.chunking.exceptions import ChunkingError
from app.embeddings.exceptions import EmbeddingError, EmbeddingInferenceError
from app.extraction.exceptions import ExtractionError
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.ingestion_job import (
    ACTIVE_JOB_STATUSES,
    IngestionJob,
    IngestionJobStatus,
)
from app.models.workspace import Workspace
from app.services.exceptions import (
    ChunkValidationError,
    DocumentNotFoundError,
    DocumentValidationError,
    EmptyChunkSetError,
    EmptyDocumentError,
    IngestionChunkingError,
    IngestionExtractionError,
    IngestionJobConflictError,
    IngestionJobLeaseError,
    IngestionJobNotFoundError,
    IngestionJobValidationError,
    QueueCapacityExceededError,
    StaleJobRecoveryError,
    UnsupportedDocumentTypeError,
)
from app.storage.exceptions import StorageError, StorageFileNotFoundError, StorageIOError

logger = logging.getLogger(__name__)


@sa.event.listens_for(Session, "after_commit")
def _emit_committed_terminal_job_metrics(session: Session) -> None:
    pending = session.info.pop("_pending_terminal_job_outcomes", None)
    if pending:
        for _tx_id, outcome in pending:
            metrics_registry.ingestion_jobs_terminal_total.inc(outcome=outcome)


@sa.event.listens_for(Session, "after_soft_rollback")
def _clear_rolled_back_terminal_job_metrics(session: Session, previous_transaction: Any) -> None:
    pending = session.info.get("_pending_terminal_job_outcomes")
    if not pending:
        return
    if not getattr(previous_transaction, "nested", False):
        session.info.pop("_pending_terminal_job_outcomes", None)
        return
    tx_id = id(previous_transaction)
    remaining = [(tid, out) for tid, out in pending if tid != tx_id]
    if remaining:
        session.info["_pending_terminal_job_outcomes"] = remaining
    else:
        session.info.pop("_pending_terminal_job_outcomes", None)

# Allowed canonical state transitions for durable ingestion jobs
VALID_JOB_TRANSITIONS: dict[IngestionJobStatus, frozenset[IngestionJobStatus]] = {
    IngestionJobStatus.QUEUED: frozenset({
        IngestionJobStatus.RUNNING,
        IngestionJobStatus.CANCELLED,
    }),
    IngestionJobStatus.RUNNING: frozenset({
        IngestionJobStatus.SUCCEEDED,
        IngestionJobStatus.RETRY_WAIT,
        IngestionJobStatus.FAILED,
        IngestionJobStatus.CANCELLED,
    }),
    IngestionJobStatus.RETRY_WAIT: frozenset({
        IngestionJobStatus.RUNNING,
        IngestionJobStatus.CANCELLED,
    }),
    IngestionJobStatus.SUCCEEDED: frozenset(),
    IngestionJobStatus.FAILED: frozenset(),
    IngestionJobStatus.CANCELLED: frozenset(),
}

# Only safe canonical snake_case identifiers may be stored in error_code
ERROR_CODE_REGEX = re.compile(r"^[a-z0-9_]{1,64}$")
ADMISSION_LOCK_KEY = int.from_bytes(
    hashlib.sha256(b"evidencedesk:ingestion_queue:admission").digest()[:8],
    byteorder="big",
    signed=True,
)


def _is_postgresql(db: Session) -> bool:
    bind = db.get_bind()
    return bool(bind is not None and bind.dialect.name == "postgresql")


def _clock_now(db: Session) -> sa.ColumnElement | datetime:
    if _is_postgresql(db):
        return sa.func.clock_timestamp()
    return datetime.now(timezone.utc)


def _clock_plus_seconds(db: Session, seconds: float) -> sa.ColumnElement | datetime:
    if _is_postgresql(db):
        return sa.func.clock_timestamp() + sa.func.make_interval(
            0, 0, 0, 0, 0, 0, sa.cast(float(seconds), sa.Float)
        )
    return datetime.now(timezone.utc) + timedelta(seconds=float(seconds))


def normalize_error_code(error_code: str) -> str:
    """Validate and return a sanitized error code identifier (never free-form messages or traces)."""
    if not isinstance(error_code, str):
        raise IngestionJobValidationError("error_code must be a string identifier.")
    cleaned = error_code.strip()
    if not ERROR_CODE_REGEX.match(cleaned):
        raise IngestionJobValidationError(
            "error_code must be a lowercase alphanumeric/underscore identifier (1-64 chars, e.g. 'extraction_failed')."
        )
    return cleaned


def sanitize_exception_to_error_code(exc: Exception) -> str:
    """Map an internal ingestion exception to a safe canonical error code."""
    if isinstance(exc, StorageFileNotFoundError):
        return "storage_file_not_found"
    if isinstance(exc, StorageIOError):
        return "storage_io_error"
    if isinstance(exc, StorageError):
        return "storage_error"
    if isinstance(exc, (ExtractionError, IngestionExtractionError)):
        return "extraction_failed"
    if isinstance(exc, (ChunkingError, IngestionChunkingError, EmptyChunkSetError, ChunkValidationError)):
        return "chunking_failed"
    if isinstance(exc, (EmbeddingError, EmbeddingInferenceError)):
        return "embedding_failed"
    if isinstance(exc, (OperationalError, TimeoutError)):
        return "transient_infrastructure_error"
    if isinstance(exc, DocumentNotFoundError):
        return "document_not_found"
    if isinstance(exc, (UnsupportedDocumentTypeError, EmptyDocumentError, DocumentValidationError)):
        return "invalid_document"
    return "ingestion_failed"


def is_transient_ingestion_error(exc: Exception) -> bool:
    """Classify transient infrastructure/model errors eligible for bounded retry vs permanent errors."""
    if isinstance(
        exc,
        (
            StorageFileNotFoundError,
            DocumentNotFoundError,
            ExtractionError,
            IngestionExtractionError,
            ChunkingError,
            IngestionChunkingError,
            EmptyChunkSetError,
            ChunkValidationError,
            UnsupportedDocumentTypeError,
            EmptyDocumentError,
            DocumentValidationError,
        ),
    ):
        return False
    return isinstance(
        exc,
        (
            OperationalError,
            TimeoutError,
            StorageIOError,
            EmbeddingInferenceError,
            ConnectionError,
        ),
    )


def compute_backoff_seconds(
    attempt_count: int,
    *,
    base_delay_seconds: float = 5.0,
    max_delay_seconds: float = 300.0,
) -> float:
    """Compute bounded exponential retry delay in seconds."""
    if base_delay_seconds <= 0:
        raise IngestionJobValidationError("base_delay_seconds must be positive.")
    if max_delay_seconds < base_delay_seconds:
        raise IngestionJobValidationError("max_delay_seconds must be >= base_delay_seconds.")
    exponent = max(0, int(attempt_count) - 1)
    return float(min(max_delay_seconds, base_delay_seconds * (2 ** exponent)))


def validate_job_transition(
    current: IngestionJobStatus | str,
    target: IngestionJobStatus | str,
) -> None:
    """Enforce the durable ingestion job state machine, raising IngestionJobConflictError on invalid edges."""
    cur_status = IngestionJobStatus(current)
    tgt_status = IngestionJobStatus(target)
    if tgt_status not in VALID_JOB_TRANSITIONS[cur_status]:
        raise IngestionJobConflictError(
            f"Invalid ingestion job state transition: '{cur_status.value}' -> '{tgt_status.value}'."
        )


class IngestionJobQueueService:
    """Manages PostgreSQL durable ingestion jobs with short transactions and attempt-token CAS fencing.

    Delivery Guarantee:
        Provides at-least-once execution paired with attempt-token CAS fencing and
        idempotent chunk/embedding replacement. Row locks are held only during short
        queue metadata transitions — never across parsing, embedding, or LLM calls.
    """

    def __init__(self, db: Session) -> None:
        self.db = db

    @staticmethod
    def _require_workspace_id(workspace_id: uuid.UUID | None) -> uuid.UUID:
        if workspace_id is None:
            raise IngestionJobValidationError("workspace_id is required for queue operations.")
        return workspace_id

    @staticmethod
    def _validate_positive(value: float, name: str) -> float:
        if value <= 0:
            raise IngestionJobValidationError(f"{name} must be positive, got {value}.")
        return float(value)

    def _inspect_lease_failure(
        self,
        job_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
        attempt_token: uuid.UUID,
    ) -> None:
        job = self.db.execute(
            sa.select(IngestionJob).where(
                IngestionJob.id == job_id,
                IngestionJob.workspace_id == workspace_id,
            )
        ).scalar_one_or_none()
        if job is None:
            raise IngestionJobNotFoundError(
                f"Ingestion job '{job_id}' not found in workspace '{workspace_id}'."
            )
        if job.status != IngestionJobStatus.RUNNING:
            raise IngestionJobLeaseError(
                f"Ingestion job '{job_id}' is in status '{job.status}', not 'running'."
            )
        if job.attempt_token != attempt_token:
            raise IngestionJobLeaseError(
                f"Attempt token mismatch for ingestion job '{job_id}' (superseded lease)."
            )
        raise IngestionJobLeaseError(
            f"Worker lease for ingestion job '{job_id}' has expired."
        )

    def enqueue_job(
        self,
        *,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
        max_attempts: int = 3,
        delay_seconds: float = 0.0,
        max_pending_per_workspace: int | None = None,
        max_pending_global: int | None = None,
        commit: bool = True,
    ) -> tuple[IngestionJob, bool]:
        """Idempotently enqueue an ingestion job for an active workspace-owned document.

        Enforces optional workspace and global active-job admission limits transactionally
        for newly created jobs while preserving idempotent returns for already-active jobs.
        """
        ws_id = self._require_workspace_id(workspace_id)
        if max_attempts < 1:
            raise IngestionJobValidationError("max_attempts must be >= 1.")
        if delay_seconds < 0:
            raise IngestionJobValidationError("delay_seconds must be >= 0.")

        doc = self.db.execute(
            sa.select(Document).where(
                Document.id == document_id,
                Document.workspace_id == ws_id,
            )
        ).scalar_one_or_none()
        if doc is None:
            raise DocumentNotFoundError(
                f"Document '{document_id}' not found in workspace '{ws_id}'."
            )

        ws_stmt = sa.select(Workspace).where(Workspace.id == ws_id)
        if _is_postgresql(self.db):
            ws_stmt = ws_stmt.with_for_update(read=True)
        ws = self.db.execute(ws_stmt).scalar_one_or_none()
        if ws is not None and not ws.is_active:
            raise IngestionJobConflictError("Cannot enqueue ingestion job for an inactive workspace.")
        if ws is None and _is_postgresql(self.db):
            raise IngestionJobNotFoundError(f"Workspace '{ws_id}' not found.")

        existing = self.db.execute(
            sa.select(IngestionJob).where(
                IngestionJob.document_id == document_id,
                IngestionJob.workspace_id == ws_id,
                IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
            )
        ).scalar_one_or_none()
        if existing is not None:
            return existing, False

        # Enforce admission control limits under concurrency-safe transaction lock when configured
        if max_pending_per_workspace is not None or max_pending_global is not None:
            if _is_postgresql(self.db):
                self.db.execute(sa.text("SELECT pg_advisory_xact_lock(:k)"), {"k": ADMISSION_LOCK_KEY})
                # Re-check idempotency after acquiring admission lock
                existing = self.db.execute(
                    sa.select(IngestionJob).where(
                        IngestionJob.document_id == document_id,
                        IngestionJob.workspace_id == ws_id,
                        IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
                    )
                ).scalar_one_or_none()
                if existing is not None:
                    return existing, False

            if max_pending_per_workspace is not None:
                ws_active = int(
                    self.db.execute(
                        sa.select(sa.func.count(IngestionJob.id)).where(
                            IngestionJob.workspace_id == ws_id,
                            IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
                        )
                    ).scalar_one()
                )
                if ws_active >= max_pending_per_workspace:
                    raise QueueCapacityExceededError(
                        "Workspace ingestion queue capacity reached. Retry shortly."
                    )

            if max_pending_global is not None:
                global_active = int(
                    self.db.execute(
                        sa.select(sa.func.count(IngestionJob.id)).where(
                            IngestionJob.status.in_(ACTIVE_JOB_STATUSES)
                        )
                    ).scalar_one()
                )
                if global_active >= max_pending_global:
                    raise QueueCapacityExceededError(
                        "System ingestion queue capacity reached. Retry shortly."
                    )

        next_run_expr = (
            _clock_plus_seconds(self.db, delay_seconds) if delay_seconds > 0 else _clock_now(self.db)
        )
        job = IngestionJob(
            id=uuid.uuid4(),
            workspace_id=ws_id,
            document_id=document_id,
            status=IngestionJobStatus.QUEUED,
            attempt_count=0,
            max_attempts=max_attempts,
            next_run_at=next_run_expr,
        )

        # Savepoint handles concurrent enqueue races on uq_ingestion_jobs_active_document cleanly
        # without rolling back an outer uncommitted document-creation transaction.
        try:
            with self.db.begin_nested():
                self.db.add(job)
                self.db.flush()
            if commit:
                self.db.commit()
                self.db.refresh(job)
            return job, True
        except IntegrityError:
            winner = self.db.execute(
                sa.select(IngestionJob).where(
                    IngestionJob.document_id == document_id,
                    IngestionJob.workspace_id == ws_id,
                    IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
                )
            ).scalar_one_or_none()
            if winner is not None:
                return winner, False
            raise

    def claim_next_job(
        self,
        *,
        worker_id: str,
        lease_seconds: float = 60.0,
        workspace_id: uuid.UUID | None = None,
    ) -> IngestionJob | None:
        """Atomically claim the next ready job in an active workspace using SKIP LOCKED."""
        clean_worker = (worker_id or "").strip()
        if not clean_worker or len(clean_worker) > 128:
            raise IngestionJobValidationError("worker_id must be 1-128 non-whitespace characters.")
        lease = self._validate_positive(lease_seconds, "lease_seconds")
        now_expr = _clock_now(self.db)
        lease_expr = _clock_plus_seconds(self.db, lease)

        stmt = (
            sa.select(IngestionJob.id)
            .where(
                IngestionJob.status.in_((IngestionJobStatus.QUEUED.value, IngestionJobStatus.RETRY_WAIT.value)),
                IngestionJob.next_run_at <= now_expr,
                IngestionJob.attempt_count < IngestionJob.max_attempts,
                sa.exists().where(
                    Workspace.id == IngestionJob.workspace_id,
                    Workspace.is_active.is_(True),
                ),
            )
            .order_by(IngestionJob.next_run_at.asc(), IngestionJob.created_at.asc())
            .limit(1)
        )
        if _is_postgresql(self.db):
            stmt = stmt.with_for_update(skip_locked=True)
        if workspace_id is not None:
            stmt = stmt.where(IngestionJob.workspace_id == workspace_id)

        candidate_id = self.db.execute(stmt).scalar_one_or_none()
        if candidate_id is None:
            self.db.rollback()
            return None

        attempt_token = uuid.uuid4()
        upd = (
            sa.update(IngestionJob)
            .where(IngestionJob.id == candidate_id)
            .values(
                status=IngestionJobStatus.RUNNING,
                attempt_count=IngestionJob.attempt_count + 1,
                attempt_token=attempt_token,
                worker_id=clean_worker,
                started_at=sa.func.coalesce(IngestionJob.started_at, now_expr),
                heartbeat_at=now_expr,
                lease_expires_at=lease_expr,
                updated_at=now_expr,
                error_code=None,
            )
            .returning(IngestionJob)
        )
        claimed = self.db.execute(upd).scalar_one()
        self.db.commit()
        self.db.refresh(claimed)
        return claimed

    def heartbeat(
        self,
        job_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
        attempt_token: uuid.UUID,
        lease_seconds: float = 60.0,
        worker_id: str | None = None,
    ) -> IngestionJob:
        """Extend an active, unexpired lease strictly matching `attempt_token`."""
        ws_id = self._require_workspace_id(workspace_id)
        lease = self._validate_positive(lease_seconds, "lease_seconds")
        now_expr = _clock_now(self.db)
        lease_expr = _clock_plus_seconds(self.db, lease)

        conditions = [
            IngestionJob.id == job_id,
            IngestionJob.workspace_id == ws_id,
            IngestionJob.status == IngestionJobStatus.RUNNING,
            IngestionJob.attempt_token == attempt_token,
            IngestionJob.lease_expires_at > now_expr,
        ]
        if worker_id is not None:
            conditions.append(IngestionJob.worker_id == worker_id.strip())

        upd = (
            sa.update(IngestionJob)
            .where(*conditions)
            .values(
                heartbeat_at=now_expr,
                lease_expires_at=lease_expr,
                updated_at=now_expr,
            )
            .returning(IngestionJob)
        )
        updated = self.db.execute(upd).scalar_one_or_none()
        if updated is None:
            self.db.rollback()
            self._inspect_lease_failure(job_id, workspace_id=ws_id, attempt_token=attempt_token)
        self.db.commit()
        self.db.refresh(updated)
        return updated

    def complete_job(
        self,
        job_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
        attempt_token: uuid.UUID,
    ) -> IngestionJob:
        """Mark an active, unexpired job attempt SUCCEEDED if `attempt_token` matches."""
        ws_id = self._require_workspace_id(workspace_id)
        now_expr = _clock_now(self.db)
        upd = (
            sa.update(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                IngestionJob.workspace_id == ws_id,
                IngestionJob.status == IngestionJobStatus.RUNNING,
                IngestionJob.attempt_token == attempt_token,
                IngestionJob.lease_expires_at > now_expr,
            )
            .values(
                status=IngestionJobStatus.SUCCEEDED,
                completed_at=now_expr,
                updated_at=now_expr,
                attempt_token=None,
                worker_id=None,
                lease_expires_at=None,
                error_code=None,
            )
            .returning(IngestionJob)
        )
        completed = self.db.execute(upd).scalar_one_or_none()
        if completed is None:
            self.db.rollback()
            self._inspect_lease_failure(job_id, workspace_id=ws_id, attempt_token=attempt_token)
        self.db.commit()
        self.db.refresh(completed)
        return completed

    def fail_job(
        self,
        job_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
        attempt_token: uuid.UUID,
        error_code: str,
    ) -> IngestionJob:
        """Transition an active, unexpired job attempt directly to terminal FAILED."""
        ws_id = self._require_workspace_id(workspace_id)
        clean_code = normalize_error_code(error_code)
        now_expr = _clock_now(self.db)

        upd = (
            sa.update(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                IngestionJob.workspace_id == ws_id,
                IngestionJob.status == IngestionJobStatus.RUNNING,
                IngestionJob.attempt_token == attempt_token,
                IngestionJob.lease_expires_at > now_expr,
            )
            .values(
                status=IngestionJobStatus.FAILED,
                completed_at=now_expr,
                updated_at=now_expr,
                error_code=clean_code,
                attempt_token=None,
                worker_id=None,
                lease_expires_at=None,
            )
            .returning(IngestionJob)
        )
        failed = self.db.execute(upd).scalar_one_or_none()
        if failed is None:
            self.db.rollback()
            self._inspect_lease_failure(job_id, workspace_id=ws_id, attempt_token=attempt_token)
        self.db.commit()
        self.db.refresh(failed)
        return failed

    def schedule_retry(
        self,
        job_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
        attempt_token: uuid.UUID,
        error_code: str,
        base_delay_seconds: float = 5.0,
        max_delay_seconds: float = 300.0,
    ) -> IngestionJob:
        """Schedule RETRY_WAIT with bounded exponential backoff, or transition to FAILED if exhausted."""
        ws_id = self._require_workspace_id(workspace_id)
        clean_code = normalize_error_code(error_code)
        compute_backoff_seconds(1, base_delay_seconds=base_delay_seconds, max_delay_seconds=max_delay_seconds)
        now_expr = _clock_now(self.db)

        stmt = sa.select(IngestionJob).where(
            IngestionJob.id == job_id,
            IngestionJob.workspace_id == ws_id,
        )
        if _is_postgresql(self.db):
            stmt = stmt.with_for_update()
        row = self.db.execute(stmt).scalar_one_or_none()
        if row is None:
            self.db.rollback()
            raise IngestionJobNotFoundError(
                f"Ingestion job '{job_id}' not found in workspace '{ws_id}'."
            )

        is_lease_alive = self.db.execute(
            sa.select(IngestionJob.lease_expires_at > now_expr).where(IngestionJob.id == job_id)
        ).scalar_one()

        if row.status != IngestionJobStatus.RUNNING or row.attempt_token != attempt_token or not is_lease_alive:
            self.db.rollback()
            self._inspect_lease_failure(job_id, workspace_id=ws_id, attempt_token=attempt_token)

        if row.attempt_count >= row.max_attempts:
            row.status = IngestionJobStatus.FAILED
            row.completed_at = now_expr
            row.error_code = clean_code
            row.attempt_token = None
            row.worker_id = None
            row.lease_expires_at = None
            row.updated_at = now_expr
        else:
            delay = compute_backoff_seconds(
                row.attempt_count,
                base_delay_seconds=base_delay_seconds,
                max_delay_seconds=max_delay_seconds,
            )
            row.status = IngestionJobStatus.RETRY_WAIT
            row.next_run_at = _clock_plus_seconds(self.db, delay)
            row.error_code = clean_code
            row.attempt_token = None
            row.worker_id = None
            row.lease_expires_at = None
            row.updated_at = now_expr

        self.db.commit()
        self.db.refresh(row)
        return row

    def cancel_job(
        self,
        job_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
        error_code: str = "cancelled",
        allow_running: bool = False,
        commit: bool = True,
    ) -> IngestionJob:
        """Cancel a pending/waiting job, or fence an active RUNNING job when `allow_running=True`."""
        ws_id = self._require_workspace_id(workspace_id)
        clean_code = normalize_error_code(error_code)
        now_expr = _clock_now(self.db)

        stmt = sa.select(IngestionJob).where(
            IngestionJob.id == job_id,
            IngestionJob.workspace_id == ws_id,
        )
        if _is_postgresql(self.db):
            stmt = stmt.with_for_update()
        row = self.db.execute(stmt).scalar_one_or_none()
        if row is None:
            if commit:
                self.db.rollback()
            raise IngestionJobNotFoundError(
                f"Ingestion job '{job_id}' not found in workspace '{ws_id}'."
            )

        validate_job_transition(row.status, IngestionJobStatus.CANCELLED)
        if row.status == IngestionJobStatus.RUNNING and not allow_running:
            if commit:
                self.db.rollback()
            raise IngestionJobConflictError(
                f"Ingestion job '{job_id}' is currently running; set allow_running=True to fence and cancel."
            )

        row.status = IngestionJobStatus.CANCELLED
        row.completed_at = now_expr
        row.error_code = clean_code
        row.attempt_token = None
        row.worker_id = None
        row.lease_expires_at = None
        row.updated_at = now_expr
        active_tx = self.db.get_nested_transaction() or self.db.get_transaction()
        tx_id = id(active_tx) if active_tx is not None else 0
        self.db.info.setdefault("_pending_terminal_job_outcomes", []).append((tx_id, "cancelled"))
        if commit:
            self.db.commit()
            self.db.refresh(row)
        else:
            self.db.flush()
        return row

    def cancel_workspace_jobs(
        self,
        workspace_id: uuid.UUID,
        *,
        error_code: str = "workspace_inactive",
        commit: bool = False,
    ) -> int:
        """Cancel all active jobs for a deactivated workspace, fencing workers and syncing PROCESSING docs."""
        ws_id = self._require_workspace_id(workspace_id)
        clean_code = normalize_error_code(error_code)
        now_expr = _clock_now(self.db)

        stmt = (
            sa.select(IngestionJob)
            .join(
                Document,
                sa.and_(
                    Document.id == IngestionJob.document_id,
                    Document.workspace_id == IngestionJob.workspace_id,
                ),
            )
            .where(
                IngestionJob.workspace_id == ws_id,
                IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
            )
        )
        if _is_postgresql(self.db):
            stmt = stmt.with_for_update(of=[Document, IngestionJob])
        active_rows = list(self.db.execute(stmt).scalars().all())
        for row in active_rows:
            doc = self.db.get(Document, row.document_id)
            if doc is not None and doc.status == DocumentStatus.PROCESSING:
                has_chunks = self._document_has_chunks(row.document_id, ws_id)
                doc.status = DocumentStatus.READY if has_chunks else DocumentStatus.FAILED
                doc.updated_at = now_expr
            row.status = IngestionJobStatus.CANCELLED
            row.completed_at = now_expr
            row.error_code = clean_code
            row.attempt_token = None
            row.worker_id = None
            row.lease_expires_at = None
            row.updated_at = now_expr
        if commit:
            self.db.commit()
        elif active_rows:
            self.db.flush()
        return len(active_rows)

    def release_worker_leases(
        self,
        worker_id: str,
        *,
        error_code: str = "worker_shutdown",
        base_delay_seconds: float = 1.0,
        max_delay_seconds: float = 60.0,
    ) -> list[IngestionJob]:
        """Release abandoned RUNNING leases owned by `worker_id` during shutdown."""
        clean_code = normalize_error_code(error_code)
        now_expr = _clock_now(self.db)
        stmt = (
            sa.select(IngestionJob)
            .join(
                Document,
                sa.and_(
                    Document.id == IngestionJob.document_id,
                    Document.workspace_id == IngestionJob.workspace_id,
                ),
            )
            .where(
                IngestionJob.status == IngestionJobStatus.RUNNING,
                IngestionJob.worker_id == worker_id.strip(),
            )
        )
        if _is_postgresql(self.db):
            stmt = stmt.with_for_update(of=[Document, IngestionJob], skip_locked=True)

        rows = list(self.db.execute(stmt).scalars().all())
        if not rows:
            self.db.rollback()
            return []

        for row in rows:
            doc = self.db.get(Document, row.document_id)
            if row.attempt_count >= row.max_attempts:
                row.status = IngestionJobStatus.FAILED
                row.completed_at = now_expr
                if doc is not None:
                    has_chunks = self._document_has_chunks(row.document_id, row.workspace_id)
                    doc.status = DocumentStatus.READY if has_chunks else DocumentStatus.FAILED
                    doc.updated_at = now_expr
            else:
                delay = compute_backoff_seconds(
                    row.attempt_count,
                    base_delay_seconds=base_delay_seconds,
                    max_delay_seconds=max_delay_seconds,
                )
                row.status = IngestionJobStatus.RETRY_WAIT
                row.next_run_at = _clock_plus_seconds(self.db, delay)
            row.error_code = clean_code
            row.attempt_token = None
            row.worker_id = None
            row.lease_expires_at = None
            row.updated_at = now_expr

        self.db.commit()
        for row in rows:
            self.db.refresh(row)
        return rows

    def _document_has_chunks(self, document_id: uuid.UUID, workspace_id: uuid.UUID) -> bool:
        return bool(
            self.db.execute(
                sa.select(
                    sa.exists().where(
                        Chunk.document_id == document_id,
                        Chunk.workspace_id == workspace_id,
                    )
                )
            ).scalar_one()
        )

    def recover_expired_leases(
        self,
        *,
        workspace_id: uuid.UUID | None = None,
        base_delay_seconds: float = 5.0,
        max_delay_seconds: float = 300.0,
        limit: int = 100,
    ) -> list[IngestionJob]:
        """Reclaim expired RUNNING leases concurrently and synchronize parent Document status.

        Follows lock ordering `(Document, IngestionJob)` atomically via PostgreSQL
        `FOR UPDATE OF documents, ingestion_jobs SKIP LOCKED`.
        """
        if limit < 1:
            raise IngestionJobValidationError("limit must be >= 1.")
        compute_backoff_seconds(1, base_delay_seconds=base_delay_seconds, max_delay_seconds=max_delay_seconds)
        now_expr = _clock_now(self.db)

        stmt = (
            sa.select(IngestionJob)
            .join(
                Document,
                sa.and_(
                    Document.id == IngestionJob.document_id,
                    Document.workspace_id == IngestionJob.workspace_id,
                ),
            )
            .where(
                IngestionJob.status == IngestionJobStatus.RUNNING,
                IngestionJob.lease_expires_at <= now_expr,
            )
            .order_by(IngestionJob.lease_expires_at.asc())
            .limit(limit)
        )
        if _is_postgresql(self.db):
            stmt = stmt.with_for_update(of=[Document, IngestionJob], skip_locked=True)
        if workspace_id is not None:
            stmt = stmt.where(IngestionJob.workspace_id == workspace_id)

        expired_rows = list(self.db.execute(stmt).scalars().all())
        if not expired_rows:
            self.db.rollback()
            return []

        for row in expired_rows:
            doc = self.db.get(Document, row.document_id)
            if row.attempt_count >= row.max_attempts:
                row.status = IngestionJobStatus.FAILED
                row.completed_at = now_expr
                if doc is not None:
                    has_chunks = self._document_has_chunks(row.document_id, row.workspace_id)
                    doc.status = DocumentStatus.READY if has_chunks else DocumentStatus.FAILED
                    doc.updated_at = now_expr
            else:
                delay = compute_backoff_seconds(
                    row.attempt_count,
                    base_delay_seconds=base_delay_seconds,
                    max_delay_seconds=max_delay_seconds,
                )
                row.status = IngestionJobStatus.RETRY_WAIT
                row.next_run_at = _clock_plus_seconds(self.db, delay)
                if doc is not None:
                    has_chunks = self._document_has_chunks(row.document_id, row.workspace_id)
                    doc.status = DocumentStatus.READY if has_chunks else DocumentStatus.PROCESSING
                    doc.updated_at = now_expr
            row.error_code = "lease_expired"
            row.attempt_token = None
            row.worker_id = None
            row.lease_expires_at = None
            row.updated_at = now_expr

        self.db.commit()
        for row in expired_rows:
            self.db.refresh(row)
        metrics_registry.ingestion_leases_expired_total.inc(len(expired_rows))
        metrics_registry.ingestion_jobs_recovered_total.inc(len(expired_rows))
        return expired_rows

    def recover_orphan_legacy_documents(
        self,
        *,
        lease_timeout_seconds: float = 600.0,
        target_status: DocumentStatus = DocumentStatus.FAILED,
    ) -> list[uuid.UUID]:
        """One-time safe recovery ONLY for pre-queue PROCESSING documents without any active job row.

        Documents that have an active row in `ingestion_jobs` are governed exclusively
        by `recover_expired_leases` so dual lease authorities can never conflict.
        """
        if lease_timeout_seconds <= 0:
            raise StaleJobRecoveryError(f"lease_timeout_seconds must be positive, got {lease_timeout_seconds}.")

        cutoff = datetime.now(timezone.utc) - timedelta(seconds=lease_timeout_seconds)
        stmt = (
            sa.update(Document)
            .where(
                Document.status == DocumentStatus.PROCESSING,
                Document.updated_at < cutoff,
                ~sa.exists().where(
                    IngestionJob.document_id == Document.id,
                    IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
                ),
            )
            .values(status=target_status, updated_at=sa.func.now())
            .returning(Document.id)
        )
        recovered_ids = list(self.db.execute(stmt).scalars().all())
        if recovered_ids:
            self.db.commit()
            metrics_registry.ingestion_jobs_recovered_total.inc(len(recovered_ids))
        else:
            self.db.rollback()
        return recovered_ids

    def get_job(
        self,
        job_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
    ) -> IngestionJob:
        """Retrieve an ingestion job strictly scoped to `workspace_id`."""
        ws_id = self._require_workspace_id(workspace_id)
        job = self.db.execute(
            sa.select(IngestionJob).where(
                IngestionJob.id == job_id,
                IngestionJob.workspace_id == ws_id,
            )
        ).scalar_one_or_none()
        if job is None:
            raise IngestionJobNotFoundError(
                f"Ingestion job '{job_id}' not found in workspace '{ws_id}'."
            )
        return job

    def get_latest_job_for_document(
        self,
        document_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
    ) -> IngestionJob | None:
        """Retrieve the most recent ingestion job (active or terminal) for a document in workspace."""
        ws_id = self._require_workspace_id(workspace_id)
        return self.db.execute(
            sa.select(IngestionJob)
            .where(
                IngestionJob.document_id == document_id,
                IngestionJob.workspace_id == ws_id,
            )
            .order_by(IngestionJob.created_at.desc())
            .limit(1)
        ).scalar_one_or_none()

    def get_active_job_for_document(
        self,
        document_id: uuid.UUID,
        *,
        workspace_id: uuid.UUID,
    ) -> IngestionJob | None:
        """Retrieve any currently active job for a document strictly scoped to `workspace_id`."""
        ws_id = self._require_workspace_id(workspace_id)
        return self.db.execute(
            sa.select(IngestionJob).where(
                IngestionJob.document_id == document_id,
                IngestionJob.workspace_id == ws_id,
                IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
            )
        ).scalar_one_or_none()
