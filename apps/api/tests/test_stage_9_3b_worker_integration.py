"""Stage 9.3B Durable Ingestion Worker Integration, Fencing, Backpressure, Shutdown, and Crash-Recovery Tests.

Runs exclusively against isolated PostgreSQL `evidencedesk_test`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

import alembic.command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.auth.crypto import generate_api_key
from app.auth.permissions import GLOBAL_SUPERUSER_SCOPES, ROLE_PERMISSIONS, WorkspaceRole
from app.core.config import Settings, get_settings
from app.db.session import get_engine, reset_db_state
from app.embeddings.exceptions import EmbeddingInferenceError
from app.embeddings.mock import DeterministicMockEmbeddingProvider
from app.main import create_app
from app.models.api_key import APIKey
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.models.ingestion_job import IngestionJob, IngestionJobStatus
from app.models.user import DEFAULT_SYSTEM_USER_ID, User
from app.models.workspace import DEFAULT_WORKSPACE_ID, Workspace, WorkspaceMember
from app.services.document import DocumentService
from app.services.exceptions import QueueCapacityExceededError
from app.services.ingestion_queue import IngestionJobQueueService
from app.services.ingestion_worker import IngestionWorkerManager
from app.storage.local import LocalStorageService
from tests.conftest import get_isolated_test_database_url

ALEMBIC_INI_PATH = Path(__file__).resolve().parents[3] / "alembic.ini"


@pytest.fixture(scope="module")
def pg_url() -> str:
    url = get_isolated_test_database_url()
    db_name = sa.engine.make_url(url).database or ""
    assert db_name.endswith("_test"), f"Refusing non-test DB: {db_name}"
    return url


@pytest.fixture(scope="module")
def pg_engine(pg_url: str):
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", pg_url)
    alembic.command.upgrade(cfg, "head")
    eng = sa.create_engine(pg_url, pool_pre_ping=True, pool_size=12, max_overflow=12)
    try:
        yield eng
    finally:
        eng.dispose()


def _clean_pg(engine: sa.Engine) -> None:
    with Session(engine) as s:
        s.execute(sa.text("DELETE FROM ingestion_jobs"))
        s.execute(sa.text("DELETE FROM chunk_embeddings"))
        s.execute(sa.text("DELETE FROM chunks"))
        s.execute(sa.text("DELETE FROM documents"))
        s.execute(sa.text("DELETE FROM api_keys"))
        s.execute(sa.text("DELETE FROM workspace_memberships WHERE workspace_id != :dw"), {"dw": DEFAULT_WORKSPACE_ID})
        s.execute(sa.text("DELETE FROM workspaces WHERE id != :dw"), {"dw": DEFAULT_WORKSPACE_ID})
        s.execute(sa.text("DELETE FROM users WHERE id != :su"), {"su": DEFAULT_SYSTEM_USER_ID})
        s.commit()


@pytest.fixture
def env_bundle(tmp_path: Path, pg_url: str, pg_engine):
    reset_db_state()
    _clean_pg(pg_engine)
    storage_dir = tmp_path / "doc_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        DATABASE_URL=pg_url,
        DOCUMENT_STORAGE_PATH=str(storage_dir),
        EMBEDDING_PROVIDER="mock",
        APP_ENV="test",
        AUTH_ENABLED=True,
        AUTH_MODE="database",
        ALLOW_LEGACY_STATIC_KEYS=False,
        INGESTION_WORKER_ENABLED=True,
        INGESTION_WORKER_CONCURRENCY=2,
        INGESTION_POLL_INTERVAL_SECONDS=0.05,
        INGESTION_LEASE_SECONDS=2.0,
        INGESTION_HEARTBEAT_INTERVAL_SECONDS=0.4,
        INGESTION_RETRY_BASE_DELAY_SECONDS=0.1,
        INGESTION_RETRY_MAX_DELAY_SECONDS=0.5,
        INGESTION_REAPER_INTERVAL_SECONDS=0.2,
        INGESTION_SHUTDOWN_GRACE_SECONDS=2.0,
        INGESTION_MAX_ATTEMPTS=3,
        _env_file=None,
    )
    yield settings, pg_engine, storage_dir
    reset_db_state()
    _clean_pg(pg_engine)


# ----------------------------------------------------------------------
# 1. Config relationship validation
# ----------------------------------------------------------------------


def test_worker_configuration_validation_rejects_invalid_relationships(pg_url: str) -> None:
    with pytest.raises(Exception, match="INGESTION_HEARTBEAT_INTERVAL_SECONDS"):
        Settings(
            DATABASE_URL=pg_url,
            INGESTION_LEASE_SECONDS=10.0,
            INGESTION_HEARTBEAT_INTERVAL_SECONDS=10.0,
            _env_file=None,
        )
    with pytest.raises(Exception, match="INGESTION_RETRY_MAX_DELAY_SECONDS"):
        Settings(
            DATABASE_URL=pg_url,
            INGESTION_RETRY_BASE_DELAY_SECONDS=20.0,
            INGESTION_RETRY_MAX_DELAY_SECONDS=5.0,
            _env_file=None,
        )
    with pytest.raises(Exception, match="INGESTION_MAX_PENDING_JOBS_GLOBAL"):
        Settings(
            DATABASE_URL=pg_url,
            INGESTION_MAX_PENDING_JOBS_PER_WORKSPACE=50,
            INGESTION_MAX_PENDING_JOBS_GLOBAL=10,
            _env_file=None,
        )


# ----------------------------------------------------------------------
# 2. Atomic upload+enqueue, rollback compensation, orphan reconciliation
# ----------------------------------------------------------------------


def test_atomic_upload_enqueue_rollback_ambiguous_commit_and_orphan_reconcile(
    env_bundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, engine, storage_dir = env_bundle
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    storage = LocalStorageService(root_dir=storage_dir)

    with SessionLocal() as db:
        svc = DocumentService(db=db, storage=storage, settings=settings)

        # A. Pre-commit enqueue failure rolls back document and cleans storage file
        def _fail_enqueue(*args, **kwargs):
            raise QueueCapacityExceededError("queue full")

        monkeypatch.setattr(IngestionJobQueueService, "enqueue_job", _fail_enqueue)
        with pytest.raises(QueueCapacityExceededError):
            svc.create_document(
                b"# Atomic Rollback\nContent",
                "rollback.md",
                "text/markdown",
                workspace_id=DEFAULT_WORKSPACE_ID,
                enqueue_job=True,
            )
        monkeypatch.undo()

        assert db.query(Document).count() == 0
        assert storage.list_managed_files() == []

        # B. Ambiguous OperationalError during commit preserves storage file
        orig_commit = db.commit

        def _ambiguous_commit():
            raise OperationalError("COMMIT", {}, Exception("connection reset"))

        monkeypatch.setattr(db, "commit", _ambiguous_commit)
        with pytest.raises(Exception, match="ambiguous"):
            svc.create_document(
                b"# Ambiguous\nPreserve bytes",
                "ambiguous.md",
                "text/markdown",
                workspace_id=DEFAULT_WORKSPACE_ID,
                enqueue_job=True,
            )
        monkeypatch.setattr(db, "commit", orig_commit)
        files_after_ambiguous = storage.list_managed_files()
        assert len(files_after_ambiguous) == 1
        preserved_key = files_after_ambiguous[0][0]

        # C. Orphan reconciliation protects fresh files but cleans aged unreferenced files
        assert svc.reconcile_orphan_files(min_age_seconds=3600.0) == []
        assert storage.exists(preserved_key)
        # Age file beyond threshold using explicit now_ts
        deleted = svc.reconcile_orphan_files(min_age_seconds=10.0, now_ts=time.time() + 100.0)
        assert deleted == [preserved_key]
        assert not storage.exists(preserved_key)


# ----------------------------------------------------------------------
# 3. Manual ingestion idempotency, sanitized job status, backpressure
# ----------------------------------------------------------------------


def test_manual_idempotency_job_status_cross_workspace_and_backpressure(
    env_bundle,
    pg_url: str,
) -> None:
    settings, engine, _ = env_bundle
    # Tighten backpressure limit for test
    capped_settings = settings.model_copy(
        update={
            "INGESTION_WORKER_ENABLED": False,  # inspect queued jobs deterministically before drain
            "INGESTION_MAX_PENDING_JOBS_PER_WORKSPACE": 2,
            "INGESTION_MAX_PENDING_JOBS_GLOBAL": 4,
        }
    )

    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    with SessionLocal() as db:
        ws_a = Workspace(id=uuid.uuid4(), name="BP A", slug=f"bp-a-{uuid.uuid4().hex[:6]}", is_active=True)
        ws_b = Workspace(id=uuid.uuid4(), name="BP B", slug=f"bp-b-{uuid.uuid4().hex[:6]}", is_active=True)
        user = User(id=uuid.uuid4(), display_name="BP User", is_active=True, is_superuser=False)
        db.add_all([ws_a, ws_b, user])
        db.flush()
        db.add_all([
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_a.id, user_id=user.id, role=WorkspaceRole.OWNER.value, is_active=True),
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_b.id, user_id=user.id, role=WorkspaceRole.OWNER.value, is_active=True),
        ])
        db.flush()
        raw_a, pa, ha = generate_api_key(env="test", name="K-A")
        raw_b, pb, hb = generate_api_key(env="test", name="K-B")
        db.add_all([
            APIKey(id=uuid.uuid4(), user_id=user.id, workspace_id=ws_a.id, key_prefix=pa, hashed_secret=ha, name="K-A", scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]), is_active=True),
            APIKey(id=uuid.uuid4(), user_id=user.id, workspace_id=ws_b.id, key_prefix=pb, hashed_secret=hb, name="K-B", scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]), is_active=True),
        ])
        db.commit()
        ws_a_id = ws_a.id

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: capped_settings
    with TestClient(app) as client:
        # 1. Manual upload with auto_ingest=false -> no job yet
        r0 = client.post(
            "/documents?auto_ingest=false",
            headers={"X-API-Key": raw_a},
            files={"file": ("manual.md", b"# Manual\n\nContent", "text/markdown")},
        )
        assert r0.status_code == 201
        doc1 = r0.json()["id"]

        st0 = client.get(f"/documents/{doc1}/ingestion", headers={"X-API-Key": raw_a})
        assert st0.status_code == 200 and st0.json()["job"] is None

        # Cross-workspace job status & ingest -> 404
        assert client.get(f"/documents/{doc1}/ingestion", headers={"X-API-Key": raw_b}).status_code == 404
        assert client.post(f"/documents/{doc1}/ingest", headers={"X-API-Key": raw_b}).status_code == 404

        # 2. Manual ingest + idempotent repeat return same QUEUED job, zero secret exposure
        ing1 = client.post(f"/documents/{doc1}/ingest", headers={"X-API-Key": raw_a})
        assert ing1.status_code == 202
        st1 = client.get(f"/documents/{doc1}/ingestion", headers={"X-API-Key": raw_a}).json()
        job1_id = st1["job"]["id"]
        assert st1["job"]["status"] == "queued"
        assert "attempt_token" not in json.dumps(st1)
        assert "worker_id" not in json.dumps(st1)

        ing2 = client.post(f"/documents/{doc1}/ingest", headers={"X-API-Key": raw_a})
        assert ing2.status_code == 202
        assert client.get(f"/documents/{doc1}/ingestion", headers={"X-API-Key": raw_a}).json()["job"]["id"] == job1_id

        # 3. Concurrent uploads hit workspace cap=2 -> excess returns 429 cleanly with zero orphan docs/files
        def _upload(idx: int) -> int:
            resp = client.post(
                "/documents",
                headers={"X-API-Key": raw_a},
                files={"file": (f"cap_{idx}.md", f"# Cap {idx}\nBody".encode(), "text/markdown")},
            )
            return resp.status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            codes = sorted([f.result() for f in [pool.submit(_upload, i) for i in range(4)]])
        assert codes == [201, 429, 429, 429]

    with SessionLocal() as db:
        assert db.query(Document).filter(Document.workspace_id == ws_a_id).count() == 2
        assert db.query(IngestionJob).filter(IngestionJob.workspace_id == ws_a_id).count() == 2
        storage = LocalStorageService(root_dir=capped_settings.resolved_document_storage_path)
        assert len(storage.list_managed_files()) == 2


# ----------------------------------------------------------------------
# 4. Long-running ingestion with heartbeats + fault injection + retries
# ----------------------------------------------------------------------


class _BarrierEmbeddingProvider(DeterministicMockEmbeddingProvider):
    def __init__(self, entered: threading.Event, release: threading.Event):
        super().__init__()
        self.entered = entered
        self.release = release

    def embed_texts(self, texts):
        self.entered.set()
        assert self.release.wait(timeout=15.0)
        return super().embed_texts(texts)


def test_heartbeats_sustain_long_running_attempt_past_initial_lease(env_bundle) -> None:
    settings, engine, storage_dir = env_bundle
    # lease=1.0s, heartbeat=0.25s, sleep=1.8s -> without heartbeats, lease expires & fails!
    hb_settings = settings.model_copy(
        update={
            "INGESTION_LEASE_SECONDS": 1.0,
            "INGESTION_HEARTBEAT_INTERVAL_SECONDS": 0.25,
            "INGESTION_POLL_INTERVAL_SECONDS": 0.05,
        }
    )
    storage = LocalStorageService(root_dir=storage_dir)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    entered = threading.Event()
    release = threading.Event()
    worker = IngestionWorkerManager(
        settings=hb_settings,
        storage=storage,
        embedding_provider=_BarrierEmbeddingProvider(entered, release),
    )

    with SessionLocal() as db:
        doc = DocumentService(db=db, storage=storage, settings=hb_settings).create_document(
            b"# Long Running\n\nHeartbeat lease extension validation document.",
            "hb.md",
            "text/markdown",
            workspace_id=DEFAULT_WORKSPACE_ID,
            enqueue_job=True,
        )
        doc_id = doc.id

    snap = worker._claim_once()
    assert snap is not None
    run_thread = threading.Thread(target=worker.execute_claimed_attempt, args=(snap,), daemon=True)
    run_thread.start()

    assert entered.wait(timeout=5.0)
    # Wait past initial 1.0s lease; verify heartbeats keep renewing lease cleanly
    time.sleep(1.5)
    assert worker.recover_expired_leases_once() == []

    with SessionLocal() as db:
        job = db.get(IngestionJob, snap.job_id)
        assert job is not None and job.status == IngestionJobStatus.RUNNING
        assert job.heartbeat_at is not None

    release.set()
    run_thread.join(timeout=10.0)

    with SessionLocal() as db:
        doc_done = db.get(Document, doc_id)
        job_done = db.get(IngestionJob, snap.job_id)
        assert doc_done is not None and doc_done.status == DocumentStatus.READY
        assert job_done is not None and job_done.status == IngestionJobStatus.SUCCEEDED
        assert db.query(Chunk).filter(Chunk.document_id == doc_id).count() >= 1


def test_fault_injection_between_persistence_steps_is_atomic(env_bundle) -> None:
    settings, engine, storage_dir = env_bundle
    storage = LocalStorageService(root_dir=storage_dir)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    for stage_to_fail in ("before_chunks", "after_chunks_before_embeddings", "after_embeddings_before_commit"):
        with SessionLocal() as db:
            doc = DocumentService(db=db, storage=storage, settings=settings).create_document(
                b"# Fault Stage\n\nAtomic persistence boundary test.",
                f"fault_{stage_to_fail}.md",
                "text/markdown",
                workspace_id=DEFAULT_WORKSPACE_ID,
                enqueue_job=True,
                max_attempts=1,
            )
            doc_id = doc.id

        def _fault(stage: str, target=stage_to_fail) -> None:
            if stage == target:
                raise RuntimeError(f"Injected fault at {stage}")

        worker = IngestionWorkerManager(settings=settings, storage=storage, fault_hook=_fault)
        snap = worker.process_next_job_once()
        assert snap is not None

        with SessionLocal() as db:
            doc_row = db.get(Document, doc_id)
            job_row = db.get(IngestionJob, snap.job_id)
            assert doc_row is not None and doc_row.status == DocumentStatus.FAILED
            assert job_row is not None and job_row.status == IngestionJobStatus.FAILED
            assert db.query(Chunk).filter(Chunk.document_id == doc_id).count() == 0
            assert db.query(ChunkEmbedding).filter(ChunkEmbedding.document_id == doc_id).count() == 0


def test_transient_retry_exhaustion_and_permanent_failure(env_bundle) -> None:
    settings, engine, storage_dir = env_bundle
    storage = LocalStorageService(root_dir=storage_dir)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    class _FailingEmbedder(DeterministicMockEmbeddingProvider):
        def embed_texts(self, texts):
            raise EmbeddingInferenceError("Simulated GPU OOM / transient RPC")

    # A. Transient failure retries up to max_attempts=2 then marks FAILED
    with SessionLocal() as db:
        doc_t = DocumentService(db=db, storage=storage, settings=settings).create_document(
            b"# Transient\n\nRetryable test.",
            "transient.md",
            "text/markdown",
            workspace_id=DEFAULT_WORKSPACE_ID,
            enqueue_job=True,
            max_attempts=2,
        )
        doc_t_id = doc_t.id

    worker = IngestionWorkerManager(settings=settings, storage=storage, embedding_provider=_FailingEmbedder())
    s1 = worker.process_next_job_once()
    assert s1 is not None and s1.attempt_count == 1

    with SessionLocal() as db:
        j1 = db.get(IngestionJob, s1.job_id)
        assert j1 is not None and j1.status == IngestionJobStatus.RETRY_WAIT and j1.error_code == "embedding_failed"

    time.sleep(0.25)
    s2 = worker.process_next_job_once()
    assert s2 is not None and s2.attempt_count == 2

    with SessionLocal() as db:
        j2 = db.get(IngestionJob, s1.job_id)
        d2 = db.get(Document, doc_t_id)
        assert j2 is not None and j2.status == IngestionJobStatus.FAILED
        assert d2 is not None and d2.status == DocumentStatus.FAILED

    # B. Permanent missing-file failure goes straight to FAILED on attempt 1 despite max_attempts=3
    with SessionLocal() as db:
        doc_p = DocumentService(db=db, storage=storage, settings=settings).create_document(
            b"# Permanent\n\nMissing storage test.",
            "perm.md",
            "text/markdown",
            workspace_id=DEFAULT_WORKSPACE_ID,
            enqueue_job=True,
            max_attempts=3,
        )
        doc_p_id = doc_p.id
        key_p = doc_p.storage_key
    storage.delete(key_p)

    s_perm = IngestionWorkerManager(settings=settings, storage=storage).process_next_job_once()
    assert s_perm is not None and s_perm.attempt_count == 1
    with SessionLocal() as db:
        jp = db.get(IngestionJob, s_perm.job_id)
        dp = db.get(Document, doc_p_id)
        assert jp is not None and jp.status == IngestionJobStatus.FAILED and jp.error_code == "storage_file_not_found"
        assert dp is not None and dp.status == DocumentStatus.FAILED


# ----------------------------------------------------------------------
# 5. Deletion & Workspace Deactivation during active ingestion (fencing)
# ----------------------------------------------------------------------


def test_deletion_and_workspace_deactivation_during_active_ingestion_fence_workers(env_bundle) -> None:
    settings, engine, storage_dir = env_bundle
    storage = LocalStorageService(root_dir=storage_dir)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    # A. Deletion mid-flight fences worker and never resurrects document or chunks
    entered_a = threading.Event()
    release_a = threading.Event()
    worker_a = IngestionWorkerManager(
        settings=settings,
        storage=storage,
        embedding_provider=_BarrierEmbeddingProvider(entered_a, release_a),
    )

    with SessionLocal() as db:
        doc_a = DocumentService(db=db, storage=storage, settings=settings).create_document(
            b"# Delete Midflight\n\nContent",
            "del_mid.md",
            "text/markdown",
            workspace_id=DEFAULT_WORKSPACE_ID,
            enqueue_job=True,
        )
        doc_a_id = doc_a.id

    snap_a = worker_a._claim_once()
    assert snap_a is not None
    t_a = threading.Thread(target=worker_a.execute_claimed_attempt, args=(snap_a,), daemon=True)
    t_a.start()
    assert entered_a.wait(timeout=5.0)

    with SessionLocal() as db:
        DocumentService(db=db, storage=storage, settings=settings).delete_document(
            doc_a_id,
            workspace_id=DEFAULT_WORKSPACE_ID,
        )

    release_a.set()
    t_a.join(timeout=10.0)
    with SessionLocal() as db:
        assert db.get(Document, doc_a_id) is None
        assert db.query(Chunk).filter(Chunk.document_id == doc_a_id).count() == 0
        assert db.query(IngestionJob).filter(IngestionJob.document_id == doc_a_id).count() == 0

    # B. Workspace deactivation mid-flight cancels job and prevents completion
    ws_id = uuid.uuid4()
    with SessionLocal() as db:
        ws = Workspace(id=ws_id, name="Deact Mid", slug=f"deact-mid-{uuid.uuid4().hex[:6]}", is_active=True)
        db.add(ws)
        db.commit()
        doc_b = DocumentService(db=db, storage=storage, settings=settings).create_document(
            b"# Deact Midflight\n\nContent",
            "deact_mid.md",
            "text/markdown",
            workspace_id=ws_id,
            enqueue_job=True,
        )
        doc_b_id = doc_b.id

    entered_b = threading.Event()
    release_b = threading.Event()
    worker_b = IngestionWorkerManager(
        settings=settings,
        storage=storage,
        embedding_provider=_BarrierEmbeddingProvider(entered_b, release_b),
    )
    snap_b = worker_b._claim_once()
    assert snap_b is not None
    t_b = threading.Thread(target=worker_b.execute_claimed_attempt, args=(snap_b,), daemon=True)
    t_b.start()
    assert entered_b.wait(timeout=5.0)

    with SessionLocal() as db:
        ws_row = db.get(Workspace, ws_id)
        assert ws_row is not None
        ws_row.is_active = False
        IngestionJobQueueService(db).cancel_workspace_jobs(ws_id, commit=False)
        db.commit()

    release_b.set()
    t_b.join(timeout=10.0)
    with SessionLocal() as db:
        jb = db.get(IngestionJob, snap_b.job_id)
        assert jb is not None and jb.status == IngestionJobStatus.CANCELLED
        assert db.query(Chunk).filter(Chunk.document_id == doc_b_id).count() == 0


# ----------------------------------------------------------------------
# 6. Graceful shutdown fences abandoned jobs & cleans pool/threads
# ----------------------------------------------------------------------


def test_graceful_shutdown_fences_abandoned_attempt_and_cleans_pool(env_bundle) -> None:
    settings, engine, storage_dir = env_bundle
    sd_settings = settings.model_copy(
        update={
            "INGESTION_LEASE_SECONDS": 30.0,
            "INGESTION_HEARTBEAT_INTERVAL_SECONDS": 5.0,
            "INGESTION_SHUTDOWN_GRACE_SECONDS": 0.3,
        }
    )
    storage = LocalStorageService(root_dir=storage_dir)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    entered = threading.Event()
    release = threading.Event()
    worker = IngestionWorkerManager(
        settings=sd_settings,
        storage=storage,
        embedding_provider=_BarrierEmbeddingProvider(entered, release),
    )

    with SessionLocal() as db:
        doc = DocumentService(db=db, storage=storage, settings=sd_settings).create_document(
            b"# Shutdown Drain\n\nContent",
            "shutdown.md",
            "text/markdown",
            workspace_id=DEFAULT_WORKSPACE_ID,
            enqueue_job=True,
        )
        doc_id = doc.id

    import asyncio

    async def _run_and_shutdown():
        await worker.start()
        deadline = time.monotonic() + 5.0
        while not entered.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert entered.is_set()
        await worker.stop()

    asyncio.run(_run_and_shutdown())

    with SessionLocal() as db:
        job = db.execute(sa.select(IngestionJob).where(IngestionJob.document_id == doc_id)).scalar_one()
        assert job.status == IngestionJobStatus.RETRY_WAIT
        assert job.error_code == "worker_shutdown"
        assert job.attempt_token is None

    # Even if blocked thread finishes afterwards, abort_event prevents stale writes
    release.set()
    time.sleep(0.2)
    with SessionLocal() as db:
        assert db.query(Chunk).filter(Chunk.document_id == doc_id).count() == 0
    assert get_engine(settings=sd_settings).pool.checkedout() == 0


# ----------------------------------------------------------------------
# 7. Real subprocess worker crash (kill -9 / TerminateProcess) & restart recovery
# ----------------------------------------------------------------------


def test_subprocess_worker_crash_and_restart_recovery_postgresql(env_bundle, pg_url: str) -> None:
    settings, engine, storage_dir = env_bundle
    crash_settings = settings.model_copy(
        update={
            "INGESTION_LEASE_SECONDS": 1.2,
            "INGESTION_HEARTBEAT_INTERVAL_SECONDS": 0.3,
            "INGESTION_POLL_INTERVAL_SECONDS": 0.05,
            "INGESTION_RETRY_BASE_DELAY_SECONDS": 0.2,
        }
    )
    storage = LocalStorageService(root_dir=storage_dir)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    with SessionLocal() as db:
        ws = Workspace(id=uuid.uuid4(), name="Crash WS", slug=f"crash-{uuid.uuid4().hex[:6]}", is_active=True)
        user = User(id=uuid.uuid4(), display_name="Crash User", is_active=True, is_superuser=False)
        db.add_all([ws, user])
        db.flush()
        db.add(WorkspaceMember(id=uuid.uuid4(), workspace_id=ws.id, user_id=user.id, role=WorkspaceRole.OWNER.value, is_active=True))
        db.flush()
        raw_key, kp, kh = generate_api_key(env="test", name="CrashKey")
        db.add(
            APIKey(
                id=uuid.uuid4(),
                user_id=user.id,
                workspace_id=ws.id,
                key_prefix=kp,
                hashed_secret=kh,
                name="CrashKey",
                scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]),
                is_active=True,
            )
        )
        db.flush()
        doc = DocumentService(db=db, storage=storage, settings=crash_settings).create_document(
            b"# Subprocess Crash Recovery\n\nReal process kill recovery verification.",
            "crash.md",
            "text/markdown",
            workspace_id=ws.id,
            enqueue_job=True,
        )
        doc_id = doc.id

    # Spawn isolated Python child that claims job, marks PROCESSING, signals via stdout, and hangs until killed.
    child_code = """
import sys, time
from app.core.config import Settings
from app.services.ingestion_worker import IngestionWorkerManager
s = Settings(DATABASE_URL=sys.argv[1], DOCUMENT_STORAGE_PATH=sys.argv[2], EMBEDDING_PROVIDER="mock", INGESTION_LEASE_SECONDS=1.2, INGESTION_HEARTBEAT_INTERVAL_SECONDS=0.3, _env_file=None)
w = IngestionWorkerManager(settings=s, worker_id="doomed-child")
snap = w._claim_once()
assert snap is not None
w._prepare_attempt(snap)
print("CLAIMED", snap.job_id, flush=True)
time.sleep(30.0)
"""
    api_dir = str(Path(__file__).resolve().parents[1])
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = api_dir + os.pathsep + child_env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code, pg_url, str(storage_dir)],
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline().strip() if proc.stdout else ""
        assert line.startswith("CLAIMED "), f"Child failed to claim: {line} / {proc.stderr.read() if proc.stderr else ''}"
        job_id = uuid.UUID(line.split()[1])
    finally:
        # Abruptly kill crashed child process before it releases locks or completes
        proc.kill()
        proc.wait(timeout=5)

    # Wait until lease expires beyond 1.2s
    time.sleep(1.5)

    # Restart FastAPI application against evidencedesk_test: startup recovery + worker completes job cleanly
    restarted_app = create_app()
    restarted_app.dependency_overrides[get_settings] = lambda: crash_settings
    with TestClient(restarted_app) as client:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            r = client.get(f"/documents/{doc_id}", headers={"X-API-Key": raw_key})
            assert r.status_code == 200
            if r.json().get("status") == "ready":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Restarted worker did not recover and complete crashed job.")

        st = client.get(f"/documents/{doc_id}/ingestion", headers={"X-API-Key": raw_key}).json()
        assert st["job"]["id"] == str(job_id)
        assert st["job"]["status"] == "succeeded"
        assert st["job"]["attempt_count"] == 2


def test_global_backpressure_idempotent_at_capacity_and_legacy_guard(env_bundle) -> None:
    """Verify global pending cap across workspaces, idempotent enqueue at capacity, and legacy bypass guard."""
    from app.services.exceptions import DocumentBusyError
    from app.services.ingestion import IngestionService

    settings, engine, storage_dir = env_bundle
    capped = settings.model_copy(
        update={
            "INGESTION_WORKER_ENABLED": False,
            "INGESTION_MAX_PENDING_JOBS_PER_WORKSPACE": 5,
            "INGESTION_MAX_PENDING_JOBS_GLOBAL": 2,
        }
    )
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    with SessionLocal() as db:
        ws_a = Workspace(id=uuid.uuid4(), name="Glob A", slug=f"globa-{uuid.uuid4().hex[:6]}", is_active=True)
        ws_b = Workspace(id=uuid.uuid4(), name="Glob B", slug=f"globb-{uuid.uuid4().hex[:6]}", is_active=True)
        user = User(id=uuid.uuid4(), display_name="Glob User", is_active=True, is_superuser=False)
        db.add_all([ws_a, ws_b, user])
        db.flush()
        db.add_all([
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_a.id, user_id=user.id, role=WorkspaceRole.OWNER.value, is_active=True),
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_b.id, user_id=user.id, role=WorkspaceRole.OWNER.value, is_active=True),
        ])
        db.flush()
        raw_a, pa, ha = generate_api_key(env="test", name="GA")
        raw_b, pb, hb = generate_api_key(env="test", name="GB")
        db.add_all([
            APIKey(id=uuid.uuid4(), user_id=user.id, workspace_id=ws_a.id, key_prefix=pa, hashed_secret=ha, name="GA", scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]), is_active=True),
            APIKey(id=uuid.uuid4(), user_id=user.id, workspace_id=ws_b.id, key_prefix=pb, hashed_secret=hb, name="GB", scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]), is_active=True),
        ])
        db.commit()

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: capped
    with TestClient(app) as client:
        # Concurrent multi-workspace uploads racing against global cap=2
        def _upload(idx: int) -> tuple[int, str | None]:
            key = raw_a if idx % 2 == 0 else raw_b
            r = client.post(
                "/documents",
                headers={"X-API-Key": key},
                files={"file": (f"g_{idx}.md", f"# Global {idx}\nBody".encode(), "text/markdown")},
            )
            return r.status_code, (r.json().get("id") if r.status_code == 201 else None)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [f.result() for f in [pool.submit(_upload, i) for i in range(4)]]

        codes = sorted(code for code, _ in results)
        assert codes == [201, 201, 429, 429]

        # Idempotent re-ingest on an already queued document succeeds even when global capacity is full!
        created_a = [doc_id for idx, (code, doc_id) in enumerate(results) if code == 201 and idx % 2 == 0]
        if created_a:
            idem = client.post(f"/documents/{created_a[0]}/ingest", headers={"X-API-Key": raw_a})
            assert idem.status_code == 202

    # Legacy IngestionService.ingest_document must refuse to bypass active durable jobs
    with SessionLocal() as db:
        first_doc = db.execute(sa.select(Document).limit(1)).scalar_one()
        legacy = IngestionService(db=db, storage=LocalStorageService(root_dir=storage_dir), settings=capped)
        with pytest.raises(DocumentBusyError, match="active durable ingestion job"):
            legacy.ingest_document(first_doc.id, workspace_id=first_doc.workspace_id)


def test_lease_expiry_during_persistence_rolls_back_and_deactivation_syncs_doc(env_bundle) -> None:
    """Verify mid-persistence lease expiry rolls back atomically and workspace deactivation syncs PROCESSING docs."""
    settings, engine, storage_dir = env_bundle
    short_lease_settings = settings.model_copy(
        update={
            "INGESTION_LEASE_SECONDS": 0.35,
            "INGESTION_HEARTBEAT_INTERVAL_SECONDS": 0.25,
        }
    )
    storage = LocalStorageService(root_dir=storage_dir)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    with SessionLocal() as db:
        ws = Workspace(id=uuid.uuid4(), name="Sync WS", slug=f"sync-{uuid.uuid4().hex[:6]}", is_active=True)
        db.add(ws)
        db.flush()
        doc1 = DocumentService(db=db, storage=storage, settings=short_lease_settings).create_document(
            b"# Lease Expire Mid-Persist\n\nContent",
            "mid.md",
            "text/markdown",
            workspace_id=ws.id,
            enqueue_job=True,
        )
        doc1_id = doc1.id
        ws_id = ws.id

    def _expire_lease_before_commit(stage: str) -> None:
        if stage == "after_embeddings_before_commit":
            time.sleep(0.45)

    worker = IngestionWorkerManager(
        settings=short_lease_settings,
        storage=storage,
        fault_hook=_expire_lease_before_commit,
    )
    snap = worker.process_next_job_once()
    assert snap is not None

    # Lease expired right before commit -> rolled back cleanly, zero chunks persisted
    with SessionLocal() as db:
        assert db.query(Chunk).filter(Chunk.document_id == doc1_id).count() == 0
        assert db.query(ChunkEmbedding).filter(ChunkEmbedding.document_id == doc1_id).count() == 0
        doc_row = db.get(Document, doc1_id)
        assert doc_row is not None and doc_row.status == DocumentStatus.PROCESSING

        # Workspace deactivation while doc is PROCESSING cancels job AND syncs doc to FAILED
        IngestionJobQueueService(db).cancel_workspace_jobs(ws_id, error_code="workspace_inactive", commit=True)
        db.refresh(doc_row)
        job_row = db.execute(sa.select(IngestionJob).where(IngestionJob.document_id == doc1_id)).scalar_one()
        assert job_row.status == IngestionJobStatus.CANCELLED
        assert job_row.error_code == "workspace_inactive"
        assert doc_row.status == DocumentStatus.FAILED
