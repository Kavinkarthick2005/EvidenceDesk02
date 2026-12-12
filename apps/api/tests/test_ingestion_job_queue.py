"""PostgreSQL adversarial, concurrency, and schema tests for Stage 9.3A durable ingestion queue.

Runs exclusively against `evidencedesk_test` and cleans up all synthetic test data in teardown.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
import uuid

import alembic.command
from alembic.config import Config
import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.models.document import Document, DocumentStatus
from app.models.ingestion_job import IngestionJob, IngestionJobStatus
from app.models.workspace import Workspace
from app.services.exceptions import (
    DocumentNotFoundError,
    IngestionJobConflictError,
    IngestionJobLeaseError,
    IngestionJobNotFoundError,
    IngestionJobValidationError,
)
from app.services.ingestion_queue import (
    IngestionJobQueueService,
    compute_backoff_seconds,
    normalize_error_code,
    validate_job_transition,
)
from tests.conftest import get_isolated_test_database_url

ALEMBIC_INI_PATH = Path(__file__).resolve().parents[3] / "alembic.ini"


def _make_alembic_cfg(db_url: str) -> Config:
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


@pytest.fixture(scope="module")
def pg_test_url() -> str:
    url = get_isolated_test_database_url()
    db_name = sa.engine.make_url(url).database or ""
    assert db_name.endswith("_test"), f"Refusing non-test database: {db_name}"
    return url


@pytest.fixture(scope="module")
def pg_engine(pg_test_url: str):
    cfg = _make_alembic_cfg(pg_test_url)
    alembic.command.upgrade(cfg, "head")
    eng = sa.create_engine(pg_test_url, pool_pre_ping=True, pool_size=12, max_overflow=12)
    try:
        yield eng
    finally:
        eng.dispose()


@pytest.fixture
def queue_env(pg_engine):
    """Provision two isolated workspaces with synthetic documents and clean up afterwards."""
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    suffix = uuid.uuid4().hex[:8]
    ws_a_id = uuid.uuid4()
    ws_b_id = uuid.uuid4()
    doc_a1_id = uuid.uuid4()
    doc_a2_id = uuid.uuid4()
    doc_b1_id = uuid.uuid4()

    with SessionLocal() as db:
        ws_a = Workspace(id=ws_a_id, name=f"Queue Alpha {suffix}", slug=f"q-alpha-{suffix}", is_active=True)
        ws_b = Workspace(id=ws_b_id, name=f"Queue Beta {suffix}", slug=f"q-beta-{suffix}", is_active=True)
        db.add_all([ws_a, ws_b])
        db.flush()

        docs = [
            Document(
                id=doc_a1_id,
                original_filename="a1.md",
                content_type="text/markdown",
                size_bytes=128,
                sha256="a" * 64,
                storage_key=f"q-test/{ws_a_id}/{doc_a1_id}.md",
                status=DocumentStatus.UPLOADED,
                workspace_id=ws_a_id,
            ),
            Document(
                id=doc_a2_id,
                original_filename="a2.md",
                content_type="text/markdown",
                size_bytes=256,
                sha256="b" * 64,
                storage_key=f"q-test/{ws_a_id}/{doc_a2_id}.md",
                status=DocumentStatus.UPLOADED,
                workspace_id=ws_a_id,
            ),
            Document(
                id=doc_b1_id,
                original_filename="b1.md",
                content_type="text/markdown",
                size_bytes=512,
                sha256="c" * 64,
                storage_key=f"q-test/{ws_b_id}/{doc_b1_id}.md",
                status=DocumentStatus.UPLOADED,
                workspace_id=ws_b_id,
            ),
        ]
        db.add_all(docs)
        db.commit()

    yield {
        "SessionLocal": SessionLocal,
        "ws_a_id": ws_a_id,
        "ws_b_id": ws_b_id,
        "doc_a1_id": doc_a1_id,
        "doc_a2_id": doc_a2_id,
        "doc_b1_id": doc_b1_id,
        "suffix": suffix,
    }

    with SessionLocal() as db:
        db.execute(sa.delete(IngestionJob).where(IngestionJob.workspace_id.in_([ws_a_id, ws_b_id])))
        db.execute(sa.delete(Document).where(Document.workspace_id.in_([ws_a_id, ws_b_id])))
        db.execute(sa.delete(Workspace).where(Workspace.id.in_([ws_a_id, ws_b_id])))
        db.commit()


# ----------------------------------------------------------------------
# 1. Migration 0010 upgrade & downgrade verification
# ----------------------------------------------------------------------


def test_migration_0010_upgrade_and_downgrade(pg_test_url: str, pg_engine) -> None:
    cfg = _make_alembic_cfg(pg_test_url)
    try:
        alembic.command.downgrade(cfg, "0009_create_audit_logs_table")
        insp = sa.inspect(pg_engine)
        assert not insp.has_table("ingestion_jobs")

        alembic.command.upgrade(cfg, "0010_create_ingestion_jobs_table")
        insp = sa.inspect(pg_engine)
        assert insp.has_table("ingestion_jobs")
        ix_names = {ix["name"] for ix in insp.get_indexes("ingestion_jobs")}
        assert {
            "uq_ingestion_jobs_active_document",
            "ix_ingestion_jobs_claimable",
            "ix_ingestion_jobs_running_lease_expires",
            "ix_ingestion_jobs_workspace_status",
            "ix_ingestion_jobs_document_created",
        }.issubset(ix_names)
        fk_names = {fk["name"] for fk in insp.get_foreign_keys("ingestion_jobs")}
        assert "fk_ingestion_jobs_document_workspace" in fk_names
    finally:
        alembic.command.upgrade(cfg, "head")


# ----------------------------------------------------------------------
# 2-4. Valid creation, cross-workspace rejection, duplicate active prevention
# ----------------------------------------------------------------------


def test_valid_enqueue_cross_workspace_rejection_and_duplicate_active_prevention(queue_env: dict) -> None:
    SessionLocal = queue_env["SessionLocal"]
    ws_a = queue_env["ws_a_id"]
    ws_b = queue_env["ws_b_id"]
    doc_a1 = queue_env["doc_a1_id"]

    with SessionLocal() as db:
        q = IngestionJobQueueService(db)

        # Valid enqueue
        job, created = q.enqueue_job(workspace_id=ws_a, document_id=doc_a1, max_attempts=3)
        assert created is True
        assert job.status == IngestionJobStatus.QUEUED
        assert job.attempt_count == 0
        assert job.max_attempts == 3

        # Idempotent duplicate enqueue returns same active job
        job2, created2 = q.enqueue_job(workspace_id=ws_a, document_id=doc_a1)
        assert created2 is False
        assert job2.id == job.id

        # Cross-workspace enqueue fails closed via service
        with pytest.raises(DocumentNotFoundError):
            q.enqueue_job(workspace_id=ws_b, document_id=doc_a1)

        # Database composite FK also rejects mismatched (document_id, workspace_id)
        with pytest.raises(IntegrityError):
            with db.begin_nested():
                db.add(
                    IngestionJob(
                        id=uuid.uuid4(),
                        workspace_id=ws_b,
                        document_id=doc_a1,
                        status=IngestionJobStatus.QUEUED,
                    )
                )
                db.flush()

        # Partial unique index blocks raw duplicate active insert for same doc_a1
        with pytest.raises(IntegrityError):
            with db.begin_nested():
                db.add(
                    IngestionJob(
                        id=uuid.uuid4(),
                        workspace_id=ws_a,
                        document_id=doc_a1,
                        status=IngestionJobStatus.QUEUED,
                    )
                )
                db.flush()

        # Once active job completes SUCCEEDED, re-enqueueing same doc creates a fresh job
        claimed = q.claim_next_job(worker_id="w-1", workspace_id=ws_a)
        assert claimed is not None and claimed.id == job.id
        q.complete_job(claimed.id, workspace_id=ws_a, attempt_token=claimed.attempt_token)

        job_re, created_re = q.enqueue_job(workspace_id=ws_a, document_id=doc_a1)
        assert created_re is True
        assert job_re.id != job.id


# ----------------------------------------------------------------------
# 5-6. Concurrent enqueue & concurrent worker SKIP LOCKED claims
# ----------------------------------------------------------------------


def test_concurrent_enqueue_is_idempotent(queue_env: dict) -> None:
    SessionLocal = queue_env["SessionLocal"]
    ws_a = queue_env["ws_a_id"]
    doc_a1 = queue_env["doc_a1_id"]

    def _enqueue_worker():
        with SessionLocal() as local_db:
            svc = IngestionJobQueueService(local_db)
            job, created = svc.enqueue_job(workspace_id=ws_a, document_id=doc_a1)
            return job.id, created

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = [f.result() for f in [pool.submit(_enqueue_worker) for _ in range(5)]]

    created_flags = [c for _, c in results]
    job_ids = {jid for jid, _ in results}
    assert created_flags.count(True) == 1
    assert created_flags.count(False) == 4
    assert len(job_ids) == 1


def test_concurrent_worker_claims_never_double_claim(queue_env: dict) -> None:
    SessionLocal = queue_env["SessionLocal"]
    ws_a = queue_env["ws_a_id"]
    ws_b = queue_env["ws_b_id"]
    docs = [(ws_a, queue_env["doc_a1_id"]), (ws_a, queue_env["doc_a2_id"]), (ws_b, queue_env["doc_b1_id"])]

    # Add 2 more docs in ws_a for a 5-job concurrent race across 8 workers
    extra_docs: list[uuid.UUID] = []
    with SessionLocal() as db:
        for i in range(2):
            did = uuid.uuid4()
            extra_docs.append(did)
            db.add(
                Document(
                    id=did,
                    original_filename=f"extra-{i}.md",
                    content_type="text/markdown",
                    size_bytes=64,
                    sha256=f"{i}" * 64,
                    storage_key=f"q-test/{ws_a}/{did}.md",
                    status=DocumentStatus.UPLOADED,
                    workspace_id=ws_a,
                )
            )
        db.commit()
        svc = IngestionJobQueueService(db)
        for w_id, d_id in docs:
            svc.enqueue_job(workspace_id=w_id, document_id=d_id)
        for d_id in extra_docs:
            svc.enqueue_job(workspace_id=ws_a, document_id=d_id)

    def _claim(idx: int):
        with SessionLocal() as local_db:
            svc = IngestionJobQueueService(local_db)
            claimed = svc.claim_next_job(worker_id=f"worker-{idx}", lease_seconds=30.0)
            if claimed is None:
                return None
            return (claimed.id, claimed.attempt_token, claimed.status)

    with ThreadPoolExecutor(max_workers=8) as pool:
        claimed_jobs = [f.result() for f in [pool.submit(_claim, i) for i in range(8)]]

    non_none = [j for j in claimed_jobs if j is not None]
    assert len(non_none) == 5
    assert len({jid for jid, _, _ in non_none}) == 5
    assert len({tok for _, tok, _ in non_none}) == 5
    assert all(st == IngestionJobStatus.RUNNING for _, _, st in non_none)


# ----------------------------------------------------------------------
# 7-10. Attempt-token fencing, heartbeat, expired lease & stale rejection
# ----------------------------------------------------------------------


def test_fencing_heartbeat_and_stale_worker_completion_rejection(queue_env: dict) -> None:
    SessionLocal = queue_env["SessionLocal"]
    ws_a = queue_env["ws_a_id"]
    doc_a1 = queue_env["doc_a1_id"]

    with SessionLocal() as db:
        q = IngestionJobQueueService(db)
        job, _ = q.enqueue_job(workspace_id=ws_a, document_id=doc_a1, max_attempts=3)
        c1 = q.claim_next_job(worker_id="w1", lease_seconds=5.0, workspace_id=ws_a)
        assert c1 is not None
        old_token = c1.attempt_token
        old_exp = c1.lease_expires_at

        # Wrong attempt token rejected everywhere
        wrong_token = uuid.uuid4()
        with pytest.raises(IngestionJobLeaseError):
            q.heartbeat(job.id, workspace_id=ws_a, attempt_token=wrong_token)
        with pytest.raises(IngestionJobLeaseError):
            q.complete_job(job.id, workspace_id=ws_a, attempt_token=wrong_token)
        with pytest.raises(IngestionJobLeaseError):
            q.fail_job(job.id, workspace_id=ws_a, attempt_token=wrong_token, error_code="failed")
        with pytest.raises(IngestionJobLeaseError):
            q.schedule_retry(job.id, workspace_id=ws_a, attempt_token=wrong_token, error_code="failed")

        # Valid heartbeat extends lease
        hb = q.heartbeat(job.id, workspace_id=ws_a, attempt_token=old_token, lease_seconds=60.0, worker_id="w1")
        assert hb.heartbeat_at is not None and hb.lease_expires_at >= old_exp

        # Simulate lease expiration in PostgreSQL
        db.execute(
            sa.update(IngestionJob)
            .where(IngestionJob.id == job.id)
            .values(lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=10))
        )
        db.commit()

        # Expired heartbeat & stale completion rejected immediately before recovery even runs
        with pytest.raises(IngestionJobLeaseError):
            q.heartbeat(job.id, workspace_id=ws_a, attempt_token=old_token, lease_seconds=60.0)
        with pytest.raises(IngestionJobLeaseError):
            q.complete_job(job.id, workspace_id=ws_a, attempt_token=old_token)

        # Recover expired lease with instant backoff (use SQL or base_delay check) -> reclaim by w2
        rec = q.recover_expired_leases(workspace_id=ws_a, base_delay_seconds=0.05, max_delay_seconds=1.0)
        assert len(rec) == 1 and rec[0].status == IngestionJobStatus.RETRY_WAIT
        assert rec[0].error_code == "lease_expired"
        assert rec[0].attempt_token is None

        time.sleep(0.1)
        c2 = q.claim_next_job(worker_id="w2", lease_seconds=60.0, workspace_id=ws_a)
        assert c2 is not None and c2.attempt_count == 2 and c2.attempt_token != old_token

        # Stale worker w1 with old_token cannot complete or fail w2's active attempt!
        with pytest.raises(IngestionJobLeaseError):
            q.complete_job(job.id, workspace_id=ws_a, attempt_token=old_token)
        with pytest.raises(IngestionJobLeaseError):
            q.fail_job(job.id, workspace_id=ws_a, attempt_token=old_token, error_code="stale_fail")

        # Active worker w2 completes cleanly
        done = q.complete_job(job.id, workspace_id=ws_a, attempt_token=c2.attempt_token)
        assert done.status == IngestionJobStatus.SUCCEEDED
        assert done.attempt_token is None


# ----------------------------------------------------------------------
# 11-13. Retry scheduling, max retry exhaustion, concurrent recovery
# ----------------------------------------------------------------------


def test_retry_scheduling_and_max_retry_exhaustion(queue_env: dict) -> None:
    SessionLocal = queue_env["SessionLocal"]
    ws_a = queue_env["ws_a_id"]
    doc_a1 = queue_env["doc_a1_id"]

    assert compute_backoff_seconds(1, base_delay_seconds=5.0, max_delay_seconds=20.0) == 5.0
    assert compute_backoff_seconds(2, base_delay_seconds=5.0, max_delay_seconds=20.0) == 10.0
    assert compute_backoff_seconds(4, base_delay_seconds=5.0, max_delay_seconds=20.0) == 20.0

    with pytest.raises(IngestionJobValidationError):
        normalize_error_code("Traceback (most recent call last): /secret/path")

    with SessionLocal() as db:
        q = IngestionJobQueueService(db)
        job, _ = q.enqueue_job(workspace_id=ws_a, document_id=doc_a1, max_attempts=2)

        # Attempt 1 fails -> RETRY_WAIT
        c1 = q.claim_next_job(worker_id="w1", workspace_id=ws_a)
        r1 = q.schedule_retry(
            job.id,
            workspace_id=ws_a,
            attempt_token=c1.attempt_token,
            error_code="embedding_failed",
            base_delay_seconds=0.05,
            max_delay_seconds=1.0,
        )
        assert r1.status == IngestionJobStatus.RETRY_WAIT
        assert r1.attempt_count == 1
        assert r1.error_code == "embedding_failed"

        # Immediately before delay expires -> cannot be claimed yet
        # Sleep briefly so next_run_at <= now()
        time.sleep(0.1)
        c2 = q.claim_next_job(worker_id="w2", workspace_id=ws_a)
        assert c2 is not None and c2.attempt_count == 2

        # Attempt 2 hits max_attempts=2 -> transitions to terminal FAILED
        r2 = q.schedule_retry(
            job.id,
            workspace_id=ws_a,
            attempt_token=c2.attempt_token,
            error_code="extraction_failed",
        )
        assert r2.status == IngestionJobStatus.FAILED
        assert r2.completed_at is not None
        assert r2.attempt_token is None
        assert r2.error_code == "extraction_failed"


def test_concurrent_expired_lease_recovery_postgresql(queue_env: dict) -> None:
    SessionLocal = queue_env["SessionLocal"]
    ws_a = queue_env["ws_a_id"]
    ws_b = queue_env["ws_b_id"]

    with SessionLocal() as db:
        q = IngestionJobQueueService(db)
        j1, _ = q.enqueue_job(workspace_id=ws_a, document_id=queue_env["doc_a1_id"], max_attempts=3)
        j2, _ = q.enqueue_job(workspace_id=ws_a, document_id=queue_env["doc_a2_id"], max_attempts=1)  # exhausts
        j3, _ = q.enqueue_job(workspace_id=ws_b, document_id=queue_env["doc_b1_id"], max_attempts=3)
        j1_id, j2_id, j3_id = j1.id, j2.id, j3.id

        for _ in range(3):
            assert q.claim_next_job(worker_id="crashed-worker", lease_seconds=5.0) is not None

        db.execute(
            sa.update(IngestionJob)
            .where(IngestionJob.id.in_([j1_id, j2_id, j3_id]))
            .values(lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=30))
        )
        db.commit()

    def _recover():
        with SessionLocal() as local_db:
            return [j.id for j in IngestionJobQueueService(local_db).recover_expired_leases()]

    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = [f.result() for f in [pool.submit(_recover) for _ in range(4)]]

    recovered_all = [jid for batch in batches for jid in batch]
    assert len(recovered_all) == 3
    assert set(recovered_all) == {j1_id, j2_id, j3_id}

    with SessionLocal() as db:
        r2 = db.get(IngestionJob, j2_id)
        assert r2 is not None and r2.status == IngestionJobStatus.FAILED and r2.error_code == "lease_expired"


# ----------------------------------------------------------------------
# 14-18. Cancellation, cascade delete, rollback, workspace isolation, constraints
# ----------------------------------------------------------------------


def test_cancellation_cascade_delete_rollback_isolation_and_transitions(queue_env: dict) -> None:
    SessionLocal = queue_env["SessionLocal"]
    ws_a = queue_env["ws_a_id"]
    ws_b = queue_env["ws_b_id"]
    doc_a1 = queue_env["doc_a1_id"]
    doc_a2 = queue_env["doc_a2_id"]

    # State machine validation checks
    validate_job_transition(IngestionJobStatus.QUEUED, IngestionJobStatus.RUNNING)
    with pytest.raises(IngestionJobConflictError):
        validate_job_transition(IngestionJobStatus.SUCCEEDED, IngestionJobStatus.RUNNING)
    with pytest.raises(IngestionJobConflictError):
        validate_job_transition(IngestionJobStatus.QUEUED, IngestionJobStatus.SUCCEEDED)

    with SessionLocal() as db:
        q = IngestionJobQueueService(db)

        # Rollback preserves zero uncommitted jobs
        rolled_job, created = q.enqueue_job(workspace_id=ws_a, document_id=doc_a1, commit=False)
        assert created is True
        db.rollback()
        assert q.get_active_job_for_document(doc_a1, workspace_id=ws_a) is None

        # Cancel QUEUED job
        j1, _ = q.enqueue_job(workspace_id=ws_a, document_id=doc_a1)
        # Cross-workspace isolation on get & cancel
        with pytest.raises(IngestionJobNotFoundError):
            q.get_job(j1.id, workspace_id=ws_b)
        with pytest.raises(IngestionJobNotFoundError):
            q.cancel_job(j1.id, workspace_id=ws_b)
        assert q.get_active_job_for_document(doc_a1, workspace_id=ws_b) is None

        c1 = q.cancel_job(j1.id, workspace_id=ws_a)
        assert c1.status == IngestionJobStatus.CANCELLED and c1.completed_at is not None
        # Terminal cannot re-cancel
        with pytest.raises(IngestionJobConflictError):
            q.cancel_job(j1.id, workspace_id=ws_a)

        # Running cancellation requires allow_running=True and fences in-flight worker
        j2, _ = q.enqueue_job(workspace_id=ws_a, document_id=doc_a2)
        run2 = q.claim_next_job(worker_id="w-cancel", workspace_id=ws_a)
        assert run2 is not None
        with pytest.raises(IngestionJobConflictError):
            q.cancel_job(j2.id, workspace_id=ws_a, allow_running=False)

        c2 = q.cancel_job(j2.id, workspace_id=ws_a, allow_running=True, error_code="document_deleted")
        assert c2.status == IngestionJobStatus.CANCELLED
        with pytest.raises(IngestionJobLeaseError):
            q.complete_job(j2.id, workspace_id=ws_a, attempt_token=run2.attempt_token)

        # Document deletion cascades cleanly with zero orphaned jobs
        db.execute(sa.delete(Document).where(Document.id == doc_a2))
        db.commit()
        remaining = db.execute(sa.select(IngestionJob).where(IngestionJob.document_id == doc_a2)).scalars().all()
        assert remaining == []

        # DB CHECK constraints reject inconsistent running/lease state
        with pytest.raises(IntegrityError):
            with db.begin_nested():
                db.add(
                    IngestionJob(
                        id=uuid.uuid4(),
                        workspace_id=ws_a,
                        document_id=doc_a1,
                        status=IngestionJobStatus.RUNNING,  # missing attempt_token/worker_id/lease_expires_at
                    )
                )
                db.flush()
