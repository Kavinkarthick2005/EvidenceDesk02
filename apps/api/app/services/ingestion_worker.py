"""Lifespan-managed bounded ingestion worker pool, heartbeat renewals, and fenced persistence."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging
import os
import threading
import time
import uuid

import sqlalchemy as sa
from starlette.concurrency import run_in_threadpool

from app.chunking.service import StructureAwareChunker
from app.core.config import Settings
from app.core.logging import ingestion_log_context
from app.core.metrics import metrics_registry
from app.db.roles import verify_runtime_database_privileges
from app.db.session import session_scope
from app.embeddings import EmbeddingProvider, get_embedding_provider
from app.extraction.service import ExtractionService, get_extraction_service
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.ingestion_job import IngestionJob, IngestionJobStatus
from app.models.workspace import Workspace
from app.services.chunk import ChunkPersistenceService
from app.services.embedding import EmbeddingService
from app.services.exceptions import (
    DocumentNotFoundError,
    DocumentValidationError,
    EmptyDocumentError,
    IngestionJobConflictError,
    IngestionJobLeaseError,
    IngestionJobNotFoundError,
)
from app.services.ingestion_queue import (
    IngestionJobQueueService,
    _clock_now,
    _clock_plus_seconds,
    compute_backoff_seconds,
    is_transient_ingestion_error,
    sanitize_exception_to_error_code,
)
from app.storage import get_storage_service
from app.storage.interface import StorageService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClaimedJobSnapshot:
    """Immutable snapshot of a claimed durable ingestion attempt."""

    job_id: uuid.UUID
    workspace_id: uuid.UUID
    document_id: uuid.UUID
    attempt_token: uuid.UUID
    attempt_count: int
    max_attempts: int
    lease_seconds: float


class IngestionWorkerManager:
    """Per-process bounded ingestion worker pool managed by FastAPI lifespan.

    Concurrency Scope:
        `INGESTION_WORKER_CONCURRENCY` enforces a **per-process** worker thread limit
        backed by `ThreadPoolExecutor`. Cross-process coordination relies exclusively on
        PostgreSQL `FOR UPDATE SKIP LOCKED` claims, lease timeouts, and `attempt_token`
        CAS fencing.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        worker_id: str | None = None,
        storage: StorageService | None = None,
        extraction_service: ExtractionService | None = None,
        chunker: StructureAwareChunker | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        fault_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.worker_id = (worker_id or f"ed-worker-{os.getpid()}-{uuid.uuid4().hex[:8]}")[:128]
        self._storage = storage
        self._extraction_service = extraction_service
        self._chunker = chunker
        self._embedding_provider = embedding_provider
        self._fault_hook = fault_hook

        self._executor: ThreadPoolExecutor | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wakeup_event: asyncio.Event | None = None
        self._stop_event = threading.Event()
        self._supervisor_task: asyncio.Task[None] | None = None
        self._reaper_task: asyncio.Task[None] | None = None
        self._reconcile_task: asyncio.Task[None] | None = None

        self._lock = threading.Lock()
        self._reconcile_lock = threading.Lock()
        self._in_flight: dict[Future[None], tuple[ClaimedJobSnapshot, threading.Event]] = {}

    def _get_storage(self) -> StorageService:
        return self._storage or get_storage_service(self.settings)

    def _get_extraction(self) -> ExtractionService:
        return self._extraction_service or get_extraction_service()

    def _get_chunker(self) -> StructureAwareChunker:
        return self._chunker or StructureAwareChunker()

    def _get_embedding_provider(self) -> EmbeddingProvider:
        return self._embedding_provider or get_embedding_provider(self.settings)

    @property
    def is_running(self) -> bool:
        return self._executor is not None and not self._stop_event.is_set()

    def notify(self) -> None:
        """Wake the local worker supervisor immediately after a committed enqueue."""
        loop = self._loop
        ev = self._wakeup_event
        if loop is None or ev is None or self._stop_event.is_set():
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is loop:
            ev.set()
        elif not loop.is_closed():
            loop.call_soon_threadsafe(ev.set)

    def _verify_schema_revision(self) -> None:
        verify_runtime_database_privileges(self.settings)
        expected = (self.settings.EXPECTED_ALEMBIC_REVISION or "").strip()
        if not expected:
            return
        with session_scope(settings=self.settings) as session:
            if session.get_bind().dialect.name != "postgresql":
                return
            actual = session.execute(sa.text("SELECT version_num FROM alembic_version LIMIT 1")).scalar_one_or_none()
            if actual != expected:
                raise RuntimeError(
                    f"Refusing to start ingestion worker against incompatible schema revision: "
                    f"expected='{expected}', actual='{actual}'."
                )

    async def start(self) -> None:
        """Start the bounded threadpool, supervisor claim loop, and periodic lease reaper."""
        if not self.settings.INGESTION_WORKER_ENABLED:
            logger.info("Durable ingestion worker disabled by configuration.")
            return
        if self._executor is not None:
            return

        await run_in_threadpool(self._verify_schema_revision)

        self._stop_event.clear()
        self._loop = asyncio.get_running_loop()
        self._wakeup_event = asyncio.Event()
        self._executor = ThreadPoolExecutor(
            max_workers=self.settings.INGESTION_WORKER_CONCURRENCY,
            thread_name_prefix="ed-ingest",
        )
        self._supervisor_task = asyncio.create_task(self._supervisor_loop(), name="ingestion-supervisor")
        self._reaper_task = asyncio.create_task(self._reaper_loop(), name="ingestion-reaper")
        if self.settings.INGESTION_ORPHAN_RECONCILE_ENABLED:
            self._reconcile_task = asyncio.create_task(self._orphan_reconcile_loop(), name="ingestion-orphan-reconciler")
        logger.info(
            "Started durable ingestion worker '%s' (per-process concurrency=%d, lease=%.1fs, heartbeat=%.1fs).",
            self.worker_id,
            self.settings.INGESTION_WORKER_CONCURRENCY,
            self.settings.INGESTION_LEASE_SECONDS,
            self.settings.INGESTION_HEARTBEAT_INTERVAL_SECONDS,
        )

    async def stop(self) -> None:
        """Gracefully stop claiming new jobs, drain within grace window, and fence abandoned attempts."""
        self._stop_event.set()
        if self._wakeup_event is not None:
            self._wakeup_event.set()

        for task in (self._supervisor_task, self._reaper_task, self._reconcile_task):
            if task is not None and not task.done():
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._supervisor_task = None
        self._reaper_task = None
        self._reconcile_task = None

        # Drain active futures up to INGESTION_SHUTDOWN_GRACE_SECONDS while keeping heartbeats alive
        deadline = asyncio.get_running_loop().time() + float(self.settings.INGESTION_SHUTDOWN_GRACE_SECONDS)
        while True:
            with self._lock:
                remaining = [fut for fut in self._in_flight if not fut.done()]
            if not remaining:
                break
            time_left = deadline - asyncio.get_running_loop().time()
            if time_left <= 0:
                break
            await asyncio.sleep(min(0.1, time_left))

        with self._lock:
            abandoned = [(fut, snap, ev) for fut, (snap, ev) in self._in_flight.items() if not fut.done()]

        if abandoned:
            logger.warning(
                "Graceful shutdown timeout reached for worker '%s' with %d active attempt(s); fencing abandoned leases.",
                self.worker_id,
                len(abandoned),
            )
            for _, _, abort_ev in abandoned:
                abort_ev.set()
            try:
                await run_in_threadpool(self._release_abandoned_leases)
            except Exception as exc:
                logger.error("Failed releasing abandoned worker leases during shutdown: %s", exc)

        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=(len(abandoned) == 0), cancel_futures=True)

        self._loop = None
        self._wakeup_event = None
        logger.info("Durable ingestion worker '%s' stopped cleanly.", self.worker_id)

    def _release_abandoned_leases(self) -> None:
        with session_scope(settings=self.settings) as session:
            released = IngestionJobQueueService(session).release_worker_leases(
                self.worker_id,
                error_code="worker_shutdown",
                base_delay_seconds=self.settings.INGESTION_RETRY_BASE_DELAY_SECONDS,
                max_delay_seconds=self.settings.INGESTION_RETRY_MAX_DELAY_SECONDS,
            )
            if released:
                logger.info("Released %d abandoned running job(s) during shutdown.", len(released))

    async def _supervisor_loop(self) -> None:
        poll_interval = float(self.settings.INGESTION_POLL_INTERVAL_SECONDS)
        while not self._stop_event.is_set():
            claimed_any = False
            while not self._stop_event.is_set():
                with self._lock:
                    active_count = sum(1 for fut in self._in_flight if not fut.done())
                if active_count >= self.settings.INGESTION_WORKER_CONCURRENCY:
                    break

                snapshot = await run_in_threadpool(self._claim_once)
                if snapshot is None:
                    break
                claimed_any = True
                self._dispatch_attempt(snapshot)

            if self._stop_event.is_set():
                break

            if not claimed_any and self._wakeup_event is not None:
                self._wakeup_event.clear()
                try:
                    await asyncio.wait_for(self._wakeup_event.wait(), timeout=poll_interval)
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(0.01)

    async def _reaper_loop(self) -> None:
        reaper_interval = float(self.settings.INGESTION_REAPER_INTERVAL_SECONDS)
        elapsed = 0.0
        step = min(0.5, reaper_interval)
        while not self._stop_event.is_set():
            await asyncio.sleep(step)
            if self._stop_event.is_set():
                break
            elapsed += step
            if elapsed >= reaper_interval:
                elapsed = 0.0
                try:
                    recovered = await run_in_threadpool(self.recover_expired_leases_once)
                    if recovered:
                        logger.warning(
                            "Periodic reaper recovered %d expired ingestion job(s).",
                            len(recovered),
                        )
                        self.notify()
                except Exception as exc:
                    logger.error("Periodic expired-lease reaper error: %s", exc, exc_info=True)

    async def _orphan_reconcile_loop(self) -> None:
        interval = float(self.settings.INGESTION_ORPHAN_RECONCILE_INTERVAL_SECONDS)
        elapsed = 0.0
        step = min(0.5, interval)
        while not self._stop_event.is_set():
            await asyncio.sleep(step)
            if self._stop_event.is_set():
                break
            elapsed += step
            if elapsed >= interval:
                elapsed = 0.0
                await run_in_threadpool(self.reconcile_orphans_once)

    def reconcile_orphans_once(self) -> list[str]:
        """Run a single non-overlapping bounded orphan-file reconciliation pass."""
        if not self._reconcile_lock.acquire(blocking=False):
            return []
        try:
            from app.services.document import DocumentService

            with session_scope(
                settings=self.settings,
                statement_timeout_ms=self.settings.DB_STATEMENT_TIMEOUT_MS,
            ) as session:
                if not sa.inspect(session.get_bind()).has_table("documents"):
                    return []
                deleted = DocumentService(
                    db=session,
                    storage=self._get_storage(),
                    settings=self.settings,
                ).reconcile_orphan_files(
                    min_age_seconds=self.settings.INGESTION_ORPHAN_MIN_AGE_SECONDS,
                    limit=self.settings.INGESTION_ORPHAN_RECONCILE_BATCH_LIMIT,
                )
            metrics_registry.orphan_reconcile_runs_total.inc(outcome="succeeded")
            if deleted:
                metrics_registry.orphan_reconcile_deleted_total.inc(len(deleted))
                logger.info("Periodic orphan reconciliation removed %d aged file(s).", len(deleted))
            return deleted
        except Exception as exc:
            metrics_registry.orphan_reconcile_runs_total.inc(outcome="error")
            logger.warning("Periodic orphan reconciliation skipped/failed: %s", type(exc).__name__)
            return []
        finally:
            self._reconcile_lock.release()

    def recover_expired_leases_once(self) -> list[IngestionJob]:
        """Execute a single bounded expired-lease recovery sweep."""
        with session_scope(settings=self.settings) as session:
            if not sa.inspect(session.get_bind()).has_table("ingestion_jobs"):
                return []
            return IngestionJobQueueService(session).recover_expired_leases(
                base_delay_seconds=self.settings.INGESTION_RETRY_BASE_DELAY_SECONDS,
                max_delay_seconds=self.settings.INGESTION_RETRY_MAX_DELAY_SECONDS,
                limit=50,
            )

    def _claim_once(self) -> ClaimedJobSnapshot | None:
        try:
            with session_scope(settings=self.settings) as session:
                if not sa.inspect(session.get_bind()).has_table("ingestion_jobs"):
                    return None
                job = IngestionJobQueueService(session).claim_next_job(
                    worker_id=self.worker_id,
                    lease_seconds=self.settings.INGESTION_LEASE_SECONDS,
                )
                if job is None or job.attempt_token is None:
                    return None
                if job.created_at is not None and job.started_at is not None:
                    wait_s = max(0.0, (job.started_at - job.created_at).total_seconds())
                    metrics_registry.ingestion_queue_wait_seconds.observe(wait_s)
                return ClaimedJobSnapshot(
                    job_id=job.id,
                    workspace_id=job.workspace_id,
                    document_id=job.document_id,
                    attempt_token=job.attempt_token,
                    attempt_count=job.attempt_count,
                    max_attempts=job.max_attempts,
                    lease_seconds=self.settings.INGESTION_LEASE_SECONDS,
                )
        except Exception as exc:
            logger.error("Durable ingestion claim failure on worker '%s': %s", self.worker_id, exc, exc_info=True)
            return None

    def _dispatch_attempt(self, snapshot: ClaimedJobSnapshot) -> Future[None]:
        executor = self._executor
        assert executor is not None
        abort_event = threading.Event()
        fut = executor.submit(self.execute_claimed_attempt, snapshot, abort_event)
        with self._lock:
            self._in_flight[fut] = (snapshot, abort_event)

        def _cleanup(done_fut: Future[None]) -> None:
            with self._lock:
                self._in_flight.pop(done_fut, None)
            self.notify()

        fut.add_done_callback(_cleanup)
        return fut

    def _heartbeat_loop(
        self,
        snapshot: ClaimedJobSnapshot,
        done_event: threading.Event,
        abort_event: threading.Event,
    ) -> None:
        interval = float(self.settings.INGESTION_HEARTBEAT_INTERVAL_SECONDS)
        while not done_event.is_set() and not abort_event.is_set():
            # Wait in short responsive slices so shutdown/completion exits without waiting a full interval
            step = min(0.2, interval)
            slept = 0.0
            while slept < interval:
                if done_event.wait(timeout=step) or abort_event.is_set():
                    return
                slept += step

            if done_event.is_set() or abort_event.is_set():
                return

            try:
                with session_scope(settings=self.settings) as hb_session:
                    IngestionJobQueueService(hb_session).heartbeat(
                        snapshot.job_id,
                        workspace_id=snapshot.workspace_id,
                        attempt_token=snapshot.attempt_token,
                        lease_seconds=snapshot.lease_seconds,
                        worker_id=self.worker_id,
                    )
            except (IngestionJobLeaseError, IngestionJobNotFoundError) as lease_err:
                metrics_registry.ingestion_heartbeat_failures_total.inc(reason="lease_rejected")
                logger.warning(
                    "Heartbeat rejected for job '%s' (attempt %d): %s. Fencing active attempt.",
                    snapshot.job_id,
                    snapshot.attempt_count,
                    lease_err,
                    extra={"event": "ingestion.heartbeat.rejected"},
                )
                abort_event.set()
                return
            except Exception as exc:
                metrics_registry.ingestion_heartbeat_failures_total.inc(reason="transient_error")
                logger.warning(
                    "Transient heartbeat failure for job '%s': %s",
                    snapshot.job_id,
                    type(exc).__name__,
                    extra={"event": "ingestion.heartbeat.error", "error_code": type(exc).__name__},
                )

    def _prepare_attempt(
        self,
        snapshot: ClaimedJobSnapshot,
    ) -> tuple[str, str, str]:
        """Verify workspace/doc/lease in lock order (Workspace -> Document -> IngestionJob), set PROCESSING."""
        with session_scope(settings=self.settings) as session:
            is_pg = bool(session.get_bind().dialect.name == "postgresql")
            ws_stmt = sa.select(Workspace).where(Workspace.id == snapshot.workspace_id)
            if is_pg:
                ws_stmt = ws_stmt.with_for_update(read=True)
            ws = session.execute(ws_stmt).scalar_one_or_none()
            if ws is not None and not ws.is_active:
                raise IngestionJobConflictError("workspace_inactive")

            doc_stmt = sa.select(Document).where(
                Document.id == snapshot.document_id,
                Document.workspace_id == snapshot.workspace_id,
            )
            if is_pg:
                doc_stmt = doc_stmt.with_for_update()
            doc = session.execute(doc_stmt).scalar_one_or_none()
            if doc is None:
                raise DocumentNotFoundError(f"Document '{snapshot.document_id}' was deleted.")

            job_stmt = sa.select(IngestionJob).where(
                IngestionJob.id == snapshot.job_id,
                IngestionJob.workspace_id == snapshot.workspace_id,
            )
            if is_pg:
                job_stmt = job_stmt.with_for_update()
            job = session.execute(job_stmt).scalar_one_or_none()
            now_expr = _clock_now(session)
            if job is None or job.status != IngestionJobStatus.RUNNING or job.attempt_token != snapshot.attempt_token:
                raise IngestionJobLeaseError("Job lease no longer owned by this attempt.")
            if is_pg:
                alive = session.execute(
                    sa.select(IngestionJob.lease_expires_at > now_expr).where(IngestionJob.id == snapshot.job_id)
                ).scalar_one()
                if not alive:
                    raise IngestionJobLeaseError("Job lease expired before execution began.")

            doc.status = DocumentStatus.PROCESSING
            doc.updated_at = now_expr
            storage_key = doc.storage_key
            content_type = doc.content_type
            original_filename = doc.original_filename
            session.commit()
            return storage_key, content_type, original_filename

    def _finalize_fenced_success(
        self,
        snapshot: ClaimedJobSnapshot,
        chunking_res,
        vectors: list[list[float]],
        abort_event: threading.Event,
    ) -> None:
        """Atomically persist chunks, embeddings, Document READY, and Job SUCCEEDED in ONE transaction."""
        if abort_event.is_set():
            metrics_registry.ingestion_stale_rejections_total.inc()
            raise IngestionJobLeaseError("Attempt aborted due to lost lease or worker shutdown.")

        with session_scope(
            settings=self.settings,
            statement_timeout_ms=self.settings.INGESTION_STATEMENT_TIMEOUT_MS,
        ) as session:
            is_pg = bool(session.get_bind().dialect.name == "postgresql")
            now_expr = _clock_now(session)

            # Strict lock order: Workspace (FOR SHARE) -> Document (FOR UPDATE) -> IngestionJob (FOR UPDATE)
            ws_stmt = sa.select(Workspace).where(Workspace.id == snapshot.workspace_id)
            if is_pg:
                ws_stmt = ws_stmt.with_for_update(read=True)
            ws = session.execute(ws_stmt).scalar_one_or_none()
            if ws is not None and not ws.is_active:
                session.rollback()
                raise IngestionJobConflictError("Workspace deactivated prior to completion commit.")

            doc_stmt = sa.select(Document).where(
                Document.id == snapshot.document_id,
                Document.workspace_id == snapshot.workspace_id,
            )
            if is_pg:
                doc_stmt = doc_stmt.with_for_update()
            doc = session.execute(doc_stmt).scalar_one_or_none()
            if doc is None:
                session.rollback()
                raise IngestionJobLeaseError("Document deleted prior to completion commit.")

            job_stmt = sa.select(IngestionJob).where(
                IngestionJob.id == snapshot.job_id,
                IngestionJob.workspace_id == snapshot.workspace_id,
            )
            if is_pg:
                job_stmt = job_stmt.with_for_update()
            job = session.execute(job_stmt).scalar_one_or_none()
            if job is None or job.status != IngestionJobStatus.RUNNING or job.attempt_token != snapshot.attempt_token:
                session.rollback()
                metrics_registry.ingestion_stale_rejections_total.inc()
                raise IngestionJobLeaseError("Job attempt token superseded or cancelled before completion commit.")
            if is_pg:
                alive = session.execute(
                    sa.select(IngestionJob.lease_expires_at > now_expr).where(IngestionJob.id == snapshot.job_id)
                ).scalar_one()
                if not alive:
                    session.rollback()
                    metrics_registry.ingestion_stale_rejections_total.inc()
                    raise IngestionJobLeaseError("Job lease expired before completion commit.")

            if abort_event.is_set():
                session.rollback()
                raise IngestionJobLeaseError("Attempt aborted right before persistence writes.")

            if self._fault_hook is not None:
                self._fault_hook("before_chunks")

            persisted_chunks = ChunkPersistenceService(session).store_chunks(
                document_id=snapshot.document_id,
                chunks=chunking_res,
                replace=True,
                commit=False,
                workspace_id=snapshot.workspace_id,
            )
            if self._fault_hook is not None:
                self._fault_hook("after_chunks_before_embeddings")

            EmbeddingService(
                session,
                provider=self._get_embedding_provider(),
                settings=self.settings,
            ).store_embeddings(
                document_id=snapshot.document_id,
                chunks=persisted_chunks,
                vectors=vectors,
                commit=False,
                workspace_id=snapshot.workspace_id,
            )
            if self._fault_hook is not None:
                self._fault_hook("after_embeddings_before_commit")

            if is_pg:
                still_alive = session.execute(
                    sa.select(IngestionJob.lease_expires_at > now_expr).where(IngestionJob.id == snapshot.job_id)
                ).scalar_one()
                if not still_alive:
                    session.rollback()
                    metrics_registry.ingestion_stale_rejections_total.inc()
                    raise IngestionJobLeaseError("Job lease expired during chunk/embedding persistence.")

            doc.status = DocumentStatus.READY
            doc.updated_at = now_expr

            job.status = IngestionJobStatus.SUCCEEDED
            job.completed_at = now_expr
            job.updated_at = now_expr
            job.attempt_token = None
            job.worker_id = None
            job.lease_expires_at = None
            job.error_code = None

            session.commit()
            metrics_registry.ingestion_attempts_total.inc(outcome="succeeded")
            metrics_registry.ingestion_jobs_terminal_total.inc(outcome="succeeded")

    def _finalize_fenced_failure(
        self,
        snapshot: ClaimedJobSnapshot,
        exc: Exception,
        abort_event: threading.Event,
    ) -> None:
        """Atomically record retry_wait, failure, or cancellation under strict attempt-token fencing."""
        if isinstance(exc, IngestionJobLeaseError) or abort_event.is_set():
            return

        with session_scope(settings=self.settings) as session:
            is_pg = bool(session.get_bind().dialect.name == "postgresql")
            now_expr = _clock_now(session)

            ws_stmt = sa.select(Workspace).where(Workspace.id == snapshot.workspace_id)
            if is_pg:
                ws_stmt = ws_stmt.with_for_update(read=True)
            ws = session.execute(ws_stmt).scalar_one_or_none()

            doc_stmt = sa.select(Document).where(
                Document.id == snapshot.document_id,
                Document.workspace_id == snapshot.workspace_id,
            )
            if is_pg:
                doc_stmt = doc_stmt.with_for_update()
            doc = session.execute(doc_stmt).scalar_one_or_none()
            if doc is None:
                session.rollback()
                return

            job_stmt = sa.select(IngestionJob).where(
                IngestionJob.id == snapshot.job_id,
                IngestionJob.workspace_id == snapshot.workspace_id,
            )
            if is_pg:
                job_stmt = job_stmt.with_for_update()
            job = session.execute(job_stmt).scalar_one_or_none()
            if job is None or job.status != IngestionJobStatus.RUNNING or job.attempt_token != snapshot.attempt_token:
                session.rollback()
                return
            if is_pg:
                alive = session.execute(
                    sa.select(IngestionJob.lease_expires_at > now_expr).where(IngestionJob.id == snapshot.job_id)
                ).scalar_one()
                if not alive:
                    session.rollback()
                    return

            has_chunks = bool(
                session.execute(
                    sa.select(
                        sa.exists().where(
                            Chunk.document_id == snapshot.document_id,
                            Chunk.workspace_id == snapshot.workspace_id,
                        )
                    )
                ).scalar_one()
            )

            if (ws is not None and not ws.is_active) or isinstance(exc, IngestionJobConflictError):
                job.status = IngestionJobStatus.CANCELLED
                job.completed_at = now_expr
                job.error_code = "workspace_inactive"
                doc.status = DocumentStatus.READY if has_chunks else DocumentStatus.FAILED
            else:
                error_code = sanitize_exception_to_error_code(exc)
                transient = is_transient_ingestion_error(exc)
                if (not transient) or job.attempt_count >= job.max_attempts:
                    job.status = IngestionJobStatus.FAILED
                    job.completed_at = now_expr
                    job.error_code = error_code
                    doc.status = DocumentStatus.READY if has_chunks else DocumentStatus.FAILED
                else:
                    delay = compute_backoff_seconds(
                        job.attempt_count,
                        base_delay_seconds=self.settings.INGESTION_RETRY_BASE_DELAY_SECONDS,
                        max_delay_seconds=self.settings.INGESTION_RETRY_MAX_DELAY_SECONDS,
                    )
                    job.status = IngestionJobStatus.RETRY_WAIT
                    job.next_run_at = _clock_plus_seconds(session, delay)
                    job.error_code = error_code
                    doc.status = DocumentStatus.READY if has_chunks else DocumentStatus.PROCESSING

            job.attempt_token = None
            job.worker_id = None
            job.lease_expires_at = None
            job.updated_at = now_expr
            doc.updated_at = now_expr
            session.commit()
            if job.status == IngestionJobStatus.CANCELLED:
                metrics_registry.ingestion_attempts_total.inc(outcome="cancelled")
                metrics_registry.ingestion_jobs_terminal_total.inc(outcome="cancelled")
            elif job.status == IngestionJobStatus.RETRY_WAIT:
                metrics_registry.ingestion_attempts_total.inc(outcome="failed_transient")
                metrics_registry.ingestion_retries_scheduled_total.inc()
            elif job.status == IngestionJobStatus.FAILED:
                outcome_lbl = "failed_transient" if is_transient_ingestion_error(exc) else "failed_permanent"
                metrics_registry.ingestion_attempts_total.inc(outcome=outcome_lbl)
                metrics_registry.ingestion_jobs_terminal_total.inc(outcome="failed")

    def execute_claimed_attempt(
        self,
        snapshot: ClaimedJobSnapshot,
        abort_event: threading.Event | None = None,
    ) -> None:
        """Run heartbeat thread + lock-free compute + atomic fenced final commit."""
        abort = abort_event or threading.Event()
        done = threading.Event()
        hb_thread = threading.Thread(
            target=self._heartbeat_loop,
            args=(snapshot, done, abort),
            name=f"ed-hb-{snapshot.job_id.hex[:8]}",
            daemon=True,
        )
        attempt_start = time.perf_counter()
        metrics_registry.ingestion_active_workers.inc()
        hb_thread.start()
        with ingestion_log_context(
            job_id=snapshot.job_id,
            document_id=snapshot.document_id,
            attempt_number=snapshot.attempt_count,
            workspace_id=snapshot.workspace_id,
        ):
            try:
                storage_key, content_type, original_filename = self._prepare_attempt(snapshot)
                if abort.is_set():
                    raise IngestionJobLeaseError("Aborted before reading storage.")

                content = self._get_storage().read(storage_key)
                if not content:
                    raise EmptyDocumentError("Document content is empty.")

                if abort.is_set():
                    raise IngestionJobLeaseError("Aborted before extraction.")
                parse_start = time.perf_counter()
                extraction_result = self._get_extraction().extract(
                    content=content,
                    content_type=content_type,
                    filename=original_filename,
                    max_pages=self.settings.MAX_PDF_PAGES,
                )
                if len(extraction_result.text) > self.settings.MAX_EXTRACTED_TEXT_CHARS:
                    raise DocumentValidationError(
                        f"Extracted text length ({len(extraction_result.text)}) exceeds limit "
                        f"({self.settings.MAX_EXTRACTED_TEXT_CHARS})."
                    )
                metrics_registry.rag_stage_duration_seconds.observe(
                    max(0.0, time.perf_counter() - parse_start),
                    stage="parse",
                )

                if abort.is_set():
                    raise IngestionJobLeaseError("Aborted before chunking.")
                chunk_start = time.perf_counter()
                chunking_result = self._get_chunker().chunk(
                    extraction_result,
                    document_id=snapshot.document_id,
                    config=None,
                )
                if len(chunking_result.chunks) > self.settings.MAX_DOCUMENT_CHUNKS:
                    raise DocumentValidationError(
                        f"Chunk count ({len(chunking_result.chunks)}) exceeds maximum allowed limit "
                        f"({self.settings.MAX_DOCUMENT_CHUNKS})."
                    )
                metrics_registry.rag_stage_duration_seconds.observe(
                    max(0.0, time.perf_counter() - chunk_start),
                    stage="chunk",
                )

                if abort.is_set():
                    raise IngestionJobLeaseError("Aborted before embedding.")
                provider = self._get_embedding_provider()
                texts = [c.text for c in chunking_result.chunks]
                metrics_registry.rag_embedding_batch_size.observe(float(len(texts)))
                embed_start = time.perf_counter()
                vectors = provider.embed_texts(texts) if texts else []
                metrics_registry.rag_stage_duration_seconds.observe(
                    max(0.0, time.perf_counter() - embed_start),
                    stage="embed",
                )
                if len(vectors) != len(texts):
                    raise RuntimeError("Embedding provider vector count mismatch.")
                if any(len(v) != provider.dimension for v in vectors):
                    raise RuntimeError("Embedding provider vector dimension mismatch.")

                self._finalize_fenced_success(snapshot, chunking_result, vectors, abort)
                logger.info(
                    "Durable ingestion job '%s' for doc '%s' completed atomically (attempt %d/%d).",
                    snapshot.job_id,
                    snapshot.document_id,
                    snapshot.attempt_count,
                    snapshot.max_attempts,
                    extra={"event": "ingestion.attempt.succeeded"},
                )
            except Exception as exc:
                if isinstance(exc, IngestionJobLeaseError) or abort.is_set():
                    metrics_registry.ingestion_attempts_total.inc(outcome="aborted")
                logger.error(
                    "Durable ingestion job '%s' failed on attempt %d/%d: %s",
                    snapshot.job_id,
                    snapshot.attempt_count,
                    snapshot.max_attempts,
                    type(exc).__name__,
                    extra={"event": "ingestion.attempt.failed", "error_code": type(exc).__name__},
                )
                try:
                    self._finalize_fenced_failure(snapshot, exc, abort)
                except Exception as secondary_exc:
                    logger.error(
                        "Failed recording fenced failure state for job '%s': %s",
                        snapshot.job_id,
                        type(secondary_exc).__name__,
                        extra={"event": "ingestion.failure_persist.error"},
                    )
            finally:
                done.set()
                hb_thread.join(timeout=2.0)
                metrics_registry.ingestion_active_workers.dec()
                metrics_registry.ingestion_processing_duration_seconds.observe(
                    max(0.0, time.perf_counter() - attempt_start)
                )

    def process_next_job_once(self) -> ClaimedJobSnapshot | None:
        """Synchronously claim and execute one queued/retryable job (useful for isolated tests)."""
        snapshot = self._claim_once()
        if snapshot is None:
            return None
        self.execute_claimed_attempt(snapshot)
        return snapshot
