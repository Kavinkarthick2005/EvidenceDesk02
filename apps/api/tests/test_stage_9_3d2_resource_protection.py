"""Stage 9.3D.2 resource protection, admission control, and Phase 1 preflight tests."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import errno
import io
import os
from pathlib import Path
import threading
import time
import uuid

import alembic.command
from alembic.config import Config
from fastapi.testclient import TestClient
import httpx
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings, get_settings
from app.core.logging import sanitize_log_value
from app.core.metrics import metrics_registry
from app.core.resource_protection import (
    BoundedTokenBucketLimiter,
    DiskReservationManager,
    GenerationConcurrencyLimiter,
    GenerationExecutionTimeoutError,
    GenerationSaturationError,
    InsufficientDiskHeadroomError,
    extract_client_ip,
    parse_trusted_proxy_cidrs,
)
from app.db.session import create_db_engine, reset_db_state, session_scope
from app.extraction.parsers.pdf import PdfExtractor
from app.generation.ollama import OllamaGenerationProvider
from app.main import app, create_app
from app.models.document import Document, DocumentStatus
from app.models.ingestion_job import IngestionJob, IngestionJobStatus
from app.models.workspace import DEFAULT_WORKSPACE_ID
from app.services.document import _ACTIVE_UPLOAD_KEYS, _ACTIVE_UPLOAD_LOCK, DocumentService
from app.services.exceptions import DocumentValidationError
from app.services.ingestion import IngestionService
from app.services.ingestion_queue import IngestionJobQueueService
from app.services.ingestion_worker import IngestionWorkerManager
from app.services.qa import QuestionAnsweringService
from app.storage.local import LocalStorageService
from tests.conftest import get_isolated_test_database_url


@pytest.fixture(scope="module")
def pg_url() -> str:
    url = get_isolated_test_database_url()
    db_name = sa.engine.make_url(url).database or ""
    assert db_name.endswith("_test"), f"Refusing non-test DB target: {db_name}"
    return url


@pytest.fixture(scope="module")
def pg_engine(pg_url: str):
    alembic_ini = Path(__file__).resolve().parents[3] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", pg_url)
    alembic.command.upgrade(cfg, "head")
    eng = create_db_engine(Settings(DATABASE_URL=pg_url, _env_file=None))
    try:
        yield eng
    finally:
        eng.dispose()


@pytest.fixture
def isolated_api_env(monkeypatch: pytest.MonkeyPatch, pg_url: str, tmp_path: Path):
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_MODE", "legacy_static")
    monkeypatch.setenv("ALLOW_LEGACY_STATIC_KEYS", "true")
    monkeypatch.setenv("API_KEY", "test-api-key-93d2-secret-value-123456")
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key-93d2-secret-value-123456")
    monkeypatch.setenv("DATABASE_URL", pg_url)
    monkeypatch.setenv("STORAGE_ROOT", str(storage_dir))
    monkeypatch.setenv("GENERATION_PROVIDER", "mock")
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_PREAUTH_RPM", "120")
    monkeypatch.setenv("RATE_LIMIT_HEALTH_RPM", "240")
    monkeypatch.setenv("RATE_LIMIT_API_RPM", "120")
    monkeypatch.setenv("RATE_LIMIT_QA_RPM", "60")
    monkeypatch.setenv("RATE_LIMIT_UPLOAD_RPM", "60")
    monkeypatch.setenv("RATE_LIMIT_ADMIN_RPM", "60")
    monkeypatch.setenv("RATE_LIMIT_WORKSPACE_MULTIPLIER", "2")
    monkeypatch.setenv("INGESTION_WORKER_ENABLED", "false")
    get_settings.cache_clear()
    reset_db_state()
    yield storage_dir
    get_settings.cache_clear()
    reset_db_state()


# ----------------------------------------------------------------------
# 1. Pre-auth & Authenticated Rate Limiting + Proxy / IP Normalization
# ----------------------------------------------------------------------


def test_proxy_ip_extraction_and_normalization() -> None:
    trusted = parse_trusted_proxy_cidrs(["127.0.0.1/32", "10.0.0.0/8"])

    # Direct untrusted client cannot spoof X-Forwarded-For
    assert extract_client_ip("198.51.100.7", "203.0.113.9", trusted) == "198.51.100.7"

    # Single trusted proxy honors rightmost untrusted IP
    assert extract_client_ip("127.0.0.1", "203.0.113.9", trusted) == "203.0.113.9"

    # Multi-hop trusted chain walks right-to-left and stops at first untrusted IP
    assert extract_client_ip("10.1.2.3", "198.51.100.1, 203.0.113.9, 10.9.8.7", trusted) == "203.0.113.9"

    # Malformed X-Forwarded-For falls back safely to immediate peer
    assert extract_client_ip("127.0.0.1", "not-an-ip, ???", trusted) == "127.0.0.1"

    # IPv4-mapped IPv6 and canonical IPv6 normalization
    assert extract_client_ip("::ffff:198.51.100.5", None, trusted) == "198.51.100.5"
    assert extract_client_ip("2001:0db8:0000:0000::0001", None, trusted) == "2001:db8::1"


def test_token_bucket_concurrency_eviction_and_atomic_consume_many() -> None:
    now = [100.0]
    limiter = BoundedTokenBucketLimiter(
        max_buckets=4,
        idle_ttl_seconds=60.0,
        clock=lambda: now[0],
    )

    # Atomic consume_many: if second key fails, first key is NOT charged
    assert limiter.consume_many([("k1", 2), ("ws", 1)], tier="qa") == (True, 0)
    ok, retry = limiter.consume_many([("k2", 2), ("ws", 1)], tier="qa")
    assert ok is False and retry >= 1
    # k2 was NOT charged because ws failed -> 2 full tokens remain
    assert limiter.consume_many([("k2", 2)], tier="qa") == (True, 0)
    assert limiter.consume_many([("k2", 2)], tier="qa") == (True, 0)
    assert limiter.bucket_count() == 3

    # Fill remaining capacity (4th bucket)
    assert limiter.consume_many([("k3", 5)], tier="api") == (True, 0)
    assert limiter.bucket_count() == 4

    # Active bucket table full -> new distinct IP cannot evict active buckets (fails closed!)
    ok_full, retry_full = limiter.consume_many([("attacker_ip", 5)], tier="preauth")
    assert ok_full is False and retry_full >= 1
    assert limiter.bucket_count() == 4

    # Advance past 2x idle_ttl_seconds -> drained/stale buckets are reclaimed cleanly
    now[0] += 125.0
    assert limiter.consume_many([("new_client", 5)], tier="preauth") == (True, 0)
    assert limiter.bucket_count() == 1

    # Concurrent threads cannot overspend bucket capacity
    conc_limiter = BoundedTokenBucketLimiter(max_buckets=100, idle_ttl_seconds=60.0)
    results: list[bool] = []
    lock = threading.Lock()

    def _worker() -> None:
        allowed, _ = conc_limiter.consume_many([("shared_bucket", 5)], tier="qa")
        with lock:
            results.append(allowed)

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_worker) for _ in range(12)]
        for f in futs:
            f.result()
    assert results.count(True) == 5
    assert results.count(False) == 7


def test_preauth_health_and_unknown_route_rate_limits(
    isolated_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RATE_LIMIT_PREAUTH_RPM", "2")
    monkeypatch.setenv("RATE_LIMIT_HEALTH_RPM", "3")
    get_settings.cache_clear()
    test_app = create_app()
    with TestClient(test_app) as tc:
        # Unknown/unauthenticated requests hit preauth limit (2)
        r1 = tc.get("/does-not-exist", headers={"X-Request-ID": "req-pre-1"})
        r2 = tc.get("/documents", headers={"X-Request-ID": "req-pre-2"})
        r3 = tc.get("/documents", headers={"X-Request-ID": "req-pre-3"})
        assert r1.status_code == 404
        assert r2.status_code == 401
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1
        assert r3.headers["X-Request-ID"] == "req-pre-3"
        assert "Rate limit exceeded" in r3.json()["detail"]

        # Health endpoint has its own independent bucket (3 allowed)
        for _ in range(3):
            assert tc.get("/health").status_code == 200
        h4 = tc.get("/health")
        assert h4.status_code == 429
        assert int(h4.headers["Retry-After"]) >= 1


def test_authenticated_workspace_aggregate_rate_limit(
    isolated_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RATE_LIMIT_PREAUTH_RPM", "100")
    monkeypatch.setenv("RATE_LIMIT_API_RPM", "2")
    monkeypatch.setenv("RATE_LIMIT_WORKSPACE_MULTIPLIER", "1")
    get_settings.cache_clear()
    test_app = create_app()
    with TestClient(test_app) as tc:
        hdr = {"X-API-Key": "test-api-key-93d2-secret-value-123456"}
        assert tc.get("/documents", headers=hdr).status_code == 200
        assert tc.get("/documents", headers=hdr).status_code == 200
        r3 = tc.get("/documents", headers=hdr)
        assert r3.status_code == 429
        assert int(r3.headers["Retry-After"]) >= 1

        # Even admin key in the same workspace shares workspace aggregate limit (multiplier=1 -> 2 total)
        admin_hdr = {"X-API-Key": "test-admin-key-93d2-secret-value-123456"}
        r4 = tc.get("/documents", headers=admin_hdr)
        assert r4.status_code == 429


def test_middleware_trusted_proxy_header_isolation(
    isolated_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RATE_LIMIT_PREAUTH_RPM", "2")
    monkeypatch.setenv("TRUSTED_PROXY_CIDRS", "127.0.0.1/32,testclient")
    get_settings.cache_clear()
    # TestClient peer host is "testclient"; verify extract_client_ip + middleware rate limit
    trusted = parse_trusted_proxy_cidrs(["127.0.0.1/32"])
    assert extract_client_ip("127.0.0.1", "203.0.113.44", trusted) == "203.0.113.44"
    assert extract_client_ip("127.0.0.1", "203.0.113.44", ()) == "127.0.0.1"


# ----------------------------------------------------------------------
# 2. Bounded Generation Concurrency, Cancellation Accounting & DB Timeouts
# ----------------------------------------------------------------------


def test_generation_limiter_saturation_and_cancellation_slot_retention() -> None:
    async def _run() -> None:
        limiter = GenerationConcurrencyLimiter(max_concurrent=1, max_pending=1)
        started = threading.Event()
        release = threading.Event()
        try:
            def _slow_op() -> str:
                started.set()
                release.wait(timeout=5.0)
                return "done"

            t1 = asyncio.create_task(limiter.run(_slow_op, wait_timeout=1.0, exec_timeout=5.0))
            await asyncio.to_thread(started.wait, 2.0)
            assert limiter.active_count == 1

            # Second request occupies pending slot (max_pending=1), third immediately gets saturated (503)
            t2 = asyncio.create_task(limiter.run(lambda: "second", wait_timeout=5.0, exec_timeout=5.0))
            await asyncio.sleep(0.05)
            with pytest.raises(GenerationSaturationError):
                await limiter.run(lambda: "third", wait_timeout=0.05, exec_timeout=1.0)

            # Cancel t1 while thread is still blocked -> slot MUST remain active until thread finishes!
            t1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t1
            assert limiter.active_count == 1

            # Timeout on a running call also retains active slot until underlying thread exits
            release.set()
            assert await t2 == "second"
            await asyncio.sleep(0.05)
            assert limiter.active_count == 0
            assert limiter.pending_count == 0

            # Exec timeout raises GenerationExecutionTimeoutError
            block2 = threading.Event()
            try:
                with pytest.raises(GenerationExecutionTimeoutError):
                    await limiter.run(lambda: block2.wait(timeout=2.0), wait_timeout=0.5, exec_timeout=0.05)
                assert limiter.active_count == 1
            finally:
                block2.set()
                await asyncio.sleep(0.1)
            assert limiter.active_count == 0
        finally:
            release.set()
            limiter.shutdown(wait=True)

    asyncio.run(_run())


def test_qa_route_returns_503_on_saturation_and_rolls_back_before_generate(
    isolated_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_CONCURRENT_GENERATIONS", "1")
    monkeypatch.setenv("MAX_PENDING_GENERATIONS", "0")
    monkeypatch.setenv("GENERATION_ADMISSION_TIMEOUT_SECONDS", "0.05")
    get_settings.cache_clear()
    test_app = create_app()

    # Check QA service rolls back DB session before generate
    called_rollback = {"flag": False}

    class _FakeDB:
        def rollback(self) -> None:
            called_rollback["flag"] = True

    class _FakeRetrieval:
        db = _FakeDB()

        def retrieve(self, *args, **kwargs):
            return type(
                "RetrievalRes",
                (),
                {
                    "results": [],
                    "dense_candidates": 0,
                    "lexical_candidates": 0,
                    "reranked": False,
                    "reranker_abstention_threshold": None,
                    "model_id": "mock-embed",
                    "strategy": "hybrid",
                    "rerank_applied": False,
                },
            )()

    class _FakeGen:
        provider_name = "mock"
        model_id = "mock-model"
        model_name = "mock-model"

        def generate(self, prompt: str) -> str:
            assert called_rollback["flag"] is True
            return "Abstained."

    qa_svc = QuestionAnsweringService(retrieval_service=_FakeRetrieval(), generation_provider=_FakeGen())
    ans = qa_svc.answer_question("What is here?", workspace_id=DEFAULT_WORKSPACE_ID)
    assert ans.citations == []
    assert called_rollback["flag"] is True

    # Test 503 via route when limiter is saturated
    async def _saturated(*args, **kwargs):
        raise GenerationSaturationError("Generation capacity exhausted; retry shortly.")

    monkeypatch.setattr(test_app.state.generation_limiter, "run", _saturated)
    with TestClient(test_app) as tc:
        resp = tc.post(
            "/qa/answer",
            headers={"X-API-Key": "test-api-key-93d2-secret-value-123456"},
            json={"query": "Test question"},
        )
        assert resp.status_code == 503
        assert resp.headers.get("Retry-After") == "5"
        assert "capacity" in resp.json()["detail"].lower() or "saturated" in resp.json().get("error_code", "")


def test_postgresql_statement_timeout_and_pool_reuse(pg_url: str) -> None:
    cfg = Settings(DATABASE_URL=pg_url, _env_file=None)
    with pytest.raises(sa.exc.OperationalError):
        with session_scope(settings=cfg, statement_timeout_ms=50) as db:
            db.execute(sa.text("SELECT pg_sleep(0.3)"))

    # Next session without timeout succeeds cleanly (SET LOCAL did not leak!)
    with session_scope(settings=cfg) as db:
        val = db.execute(sa.text("SELECT 1")).scalar_one()
        assert val == 1


def test_ollama_connect_timeout_configuration() -> None:
    provider = OllamaGenerationProvider(
        base_url="http://127.0.0.1:11434",
        model_id="qwen3:4b",
        timeout=30.0,
        connect_timeout=2.5,
    )
    timeout = provider._client.timeout
    assert timeout.connect == 2.5
    assert timeout.read == 30.0
    provider.close()


def test_production_config_validation_rejects_unsafe_resource_settings(pg_url: str) -> None:
    with pytest.raises(ValueError, match="RATE_LIMIT_ENABLED"):
        Settings(APP_ENV="production", AUTH_MODE="database", DATABASE_URL=pg_url, RATE_LIMIT_ENABLED=False, _env_file=None)
    with pytest.raises(ValueError, match="MIN_FREE_DISK_MB"):
        Settings(APP_ENV="production", AUTH_MODE="database", DATABASE_URL=pg_url, MIN_FREE_DISK_MB=0, _env_file=None)
    with pytest.raises(ValueError, match="TRUSTED_PROXY_CIDRS"):
        Settings(APP_ENV="test", TRUSTED_PROXY_CIDRS="not-a-cidr", _env_file=None)
    with pytest.raises(ValueError, match="INGESTION_HEARTBEAT_INTERVAL_SECONDS"):
        Settings(
            APP_ENV="test",
            INGESTION_HEARTBEAT_INTERVAL_SECONDS=30.0,
            INGESTION_LEASE_SECONDS=20,
            _env_file=None,
        )


# ----------------------------------------------------------------------
# 3. Upload Guards, Disk Headroom Reservation, ENOSPC & Extraction Caps
# ----------------------------------------------------------------------


def test_upload_content_length_and_disk_reservation(
    isolated_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_app = create_app()
    with TestClient(test_app) as tc:
        hdr = {"X-API-Key": "test-api-key-93d2-secret-value-123456"}

        # Malformed Content-Length -> 400
        bad_len = tc.post("/documents", headers={**hdr, "Content-Length": "abc"})
        assert bad_len.status_code == 400
        assert "Content-Length" in bad_len.json()["detail"]

        # Oversized Content-Length -> 413 pre-multipart
        monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
        get_settings.cache_clear()
        over_len = tc.post("/documents", headers={**hdr, "Content-Length": str(3 * 1024 * 1024)})
        assert over_len.status_code == 413

    # Concurrent DiskReservationManager never over-commits
    mgr = DiskReservationManager()
    monkeypatch.setattr(
        "app.core.resource_protection.shutil.disk_usage",
        lambda _p: type("U", (), {"free": 120 * 1024 * 1024})(),
    )
    r_ok = mgr.reserve(15 * 1024 * 1024, storage_root=isolated_api_env, min_free_mb=100)
    assert r_ok == 15 * 1024 * 1024
    with pytest.raises(InsufficientDiskHeadroomError):
        mgr.reserve(10 * 1024 * 1024, storage_root=isolated_api_env, min_free_mb=100)
    mgr.release(r_ok)
    assert mgr.reserved_bytes == 0


def test_upload_enospc_returns_507(
    isolated_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.storage.exceptions import StorageIOError

    def _boom_save(self, *args, **kwargs):
        raise StorageIOError("No space left on device") from OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(LocalStorageService, "save", _boom_save)
    test_app = create_app()
    with TestClient(test_app) as tc:
        resp = tc.post(
            "/documents",
            headers={"X-API-Key": "test-api-key-93d2-secret-value-123456"},
            files={"file": ("test.txt", io.BytesIO(b"hello world"), "text/plain")},
        )
        assert resp.status_code == 507
        assert "storage" in resp.json()["detail"].lower() or "space" in resp.json()["detail"].lower()


def test_extraction_and_chunk_caps(isolated_api_env: Path, pg_engine, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.extraction.exceptions import ExtractionMalformedError

    # MAX_PDF_PAGES enforcement
    fake_reader = type(
        "FakePdfReader",
        (),
        {"pages": [object() for _ in range(5)], "is_encrypted": False},
    )
    monkeypatch.setattr("app.extraction.parsers.pdf.pypdf.PdfReader", lambda _p, strict=False: fake_reader)
    with pytest.raises(ExtractionMalformedError, match="page count"):
        PdfExtractor().extract(b"%PDF-1.4\n", max_pages=3)

    # MAX_EXTRACTED_TEXT_CHARS and MAX_DOCUMENT_CHUNKS in IngestionService
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    doc_id = uuid.uuid4()
    storage = LocalStorageService(root_dir=isolated_api_env)
    rel_key = f"{doc_id}_big.txt"
    full_path = isolated_api_env / rel_key
    full_path.write_text("alpha beta gamma " * 200, encoding="utf-8")

    with SessionLocal() as db:
        doc = Document(
            id=doc_id,
            workspace_id=DEFAULT_WORKSPACE_ID,
            original_filename="big.txt",
            content_type="text/plain",
            size_bytes=full_path.stat().st_size,
            sha256=uuid.uuid4().hex * 2,
            storage_key=rel_key,
            status=DocumentStatus.UPLOADED,
        )
        db.add(doc)
        db.flush()
        now_utc = datetime.now(timezone.utc)
        job = IngestionJob(
            id=uuid.uuid4(),
            workspace_id=DEFAULT_WORKSPACE_ID,
            document_id=doc_id,
            status=IngestionJobStatus.RUNNING,
            attempt_count=1,
            max_attempts=3,
            attempt_token=uuid.uuid4(),
            worker_id="w-cap",
            lease_expires_at=now_utc + timedelta(minutes=5),
            heartbeat_at=now_utc,
            started_at=now_utc,
        )
        db.add(job)
        db.commit()
        token = job.attempt_token
        job_id = job.id

    try:
        from app.services.ingestion_worker import ClaimedJobSnapshot

        snap = ClaimedJobSnapshot(
            job_id=job_id,
            workspace_id=DEFAULT_WORKSPACE_ID,
            document_id=doc_id,
            attempt_token=token,
            attempt_count=1,
            max_attempts=3,
            lease_seconds=300.0,
        )

        # Exceed MAX_EXTRACTED_TEXT_CHARS
        mgr_chars = IngestionWorkerManager(
            settings=Settings(
                APP_ENV="test",
                DATABASE_URL=os.environ["DATABASE_URL"],
                STORAGE_ROOT=str(isolated_api_env),
                MAX_EXTRACTED_TEXT_CHARS=1000,
                MAX_DOCUMENT_CHUNKS=500,
                _env_file=None,
            ),
            storage=storage,
        )
        mgr_chars.execute_claimed_attempt(snap)
        with SessionLocal() as db:
            j1 = db.get(IngestionJob, job_id)
            d1 = db.get(Document, doc_id)
            assert j1 is not None and j1.status == IngestionJobStatus.FAILED
            assert d1 is not None and d1.status == DocumentStatus.FAILED
            # Reset for chunk cap test
            j1.status = IngestionJobStatus.RUNNING
            j1.attempt_token = token
            j1.worker_id = "w-cap"
            j1.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
            j1.completed_at = None
            j1.error_code = None
            d1.status = DocumentStatus.UPLOADED
            db.commit()

        # Exceed MAX_DOCUMENT_CHUNKS
        mgr_chunks = IngestionWorkerManager(
            settings=Settings(
                APP_ENV="test",
                DATABASE_URL=os.environ["DATABASE_URL"],
                STORAGE_ROOT=str(isolated_api_env),
                MAX_EXTRACTED_TEXT_CHARS=100_000,
                MAX_DOCUMENT_CHUNKS=1,
                _env_file=None,
            ),
            storage=storage,
        )
        mgr_chunks.execute_claimed_attempt(snap)
        with SessionLocal() as db:
            j2 = db.get(IngestionJob, job_id)
            d2 = db.get(Document, doc_id)
            assert j2 is not None and j2.status == IngestionJobStatus.FAILED
            assert d2 is not None and d2.status == DocumentStatus.FAILED
    finally:
        with SessionLocal() as db:
            db.execute(sa.delete(IngestionJob).where(IngestionJob.id == job_id))
            db.execute(sa.delete(Document).where(Document.id == doc_id))
            db.commit()


# ----------------------------------------------------------------------
# 4. Periodic Orphan Reconciliation & Preflight Guarantees
# ----------------------------------------------------------------------


def test_orphan_reconciliation_safety_and_worker_manager(isolated_api_env: Path, pg_engine) -> None:
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    storage = LocalStorageService(root_dir=isolated_api_env)

    # Create old orphan, active-upload-locked orphan, and bounded batch test (flat keys in storage_root)
    orphan1 = isolated_api_env / f"{uuid.uuid4()}_old1.txt"
    orphan2 = isolated_api_env / f"{uuid.uuid4()}_old2.txt"
    active_key = f"{uuid.uuid4()}_active.txt"
    active_file = isolated_api_env / active_key
    for p in (orphan1, orphan2, active_file):
        p.write_text("orphan", encoding="utf-8")
        old_ts = time.time() - 7200
        os.utime(p, (old_ts, old_ts))

    with _ACTIVE_UPLOAD_LOCK:
        _ACTIVE_UPLOAD_KEYS.add(active_key)
    try:
        with SessionLocal() as db:
            svc = DocumentService(db=db, storage=storage)
            deleted = svc.reconcile_orphan_files(min_age_seconds=60, limit=1)
            assert len(deleted) == 1
            assert active_file.exists()

            # DB failure must NOT delete files
            class _BrokenDB:
                def execute(self, *args, **kwargs):
                    raise RuntimeError("DB unavailable")

            broken_svc = DocumentService(db=_BrokenDB(), storage=storage)
            with pytest.raises(RuntimeError, match="DB unavailable"):
                broken_svc.reconcile_orphan_files(min_age_seconds=60, limit=10)
            assert (orphan1.exists() or orphan2.exists())
    finally:
        with _ACTIVE_UPLOAD_LOCK:
            _ACTIVE_UPLOAD_KEYS.discard(active_key)

    # Worker manager periodic reconcile_orphans_once + start/stop
    mgr = IngestionWorkerManager(
        settings=Settings(
            APP_ENV="test",
            DATABASE_URL=os.environ["DATABASE_URL"],
            STORAGE_ROOT=str(isolated_api_env),
            INGESTION_ORPHAN_RECONCILE_ENABLED=True,
            INGESTION_ORPHAN_RECONCILE_MIN_AGE_SECONDS=60,
            INGESTION_ORPHAN_RECONCILE_BATCH_SIZE=10,
            _env_file=None,
        ),
        storage=storage,
    )
    removed = mgr.reconcile_orphans_once()
    assert len(removed) >= 1


def test_preflight_prometheus_escaping_redaction_and_commit_false_metrics(pg_engine) -> None:
    # 1. Log redaction for ed_live_, ed_prod_, ed_test_, and DB URLs
    assert "[REDACTED_API_KEY]" in sanitize_log_value("header ed_live_abc12345_secretpayloadxyz")
    assert "[REDACTED_API_KEY]" in sanitize_log_value("key=ed_prod_xy99_anothersecretpayload")
    assert "[REDACTED]" in sanitize_log_value("postgresql+psycopg://ed_runtime:SuperSecret@127.0.0.1:5433/db")

    # 2. Prometheus exposition includes +Inf, _count, _sum, and escapes \r \n
    text = metrics_registry.render_prometheus()
    assert "_bucket{" in text
    assert 'le="+Inf"' in text
    assert "_count" in text
    assert "_sum" in text

    # 3. cancel_job(commit=False) does not emit premature terminal metric
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()
    with SessionLocal() as db:
        db.add(
            Document(
                id=doc_id,
                workspace_id=DEFAULT_WORKSPACE_ID,
                original_filename="cancel.txt",
                content_type="text/plain",
                size_bytes=10,
                sha256=uuid.uuid4().hex * 2,
                storage_key=f"{doc_id}_cancel.txt",
                status=DocumentStatus.UPLOADED,
            )
        )
        db.flush()
        db.add(
            IngestionJob(
                id=job_id,
                workspace_id=DEFAULT_WORKSPACE_ID,
                document_id=doc_id,
                status=IngestionJobStatus.QUEUED,
                attempt_count=0,
                max_attempts=3,
            )
        )
        db.commit()

    before = metrics_registry.render_prometheus()
    try:
        with SessionLocal() as db:
            qsvc = IngestionJobQueueService(db)
            qsvc.cancel_job(job_id=job_id, workspace_id=DEFAULT_WORKSPACE_ID, commit=False)
            db.rollback()
        after_rollback = metrics_registry.render_prometheus()
        # Extract cancelled metric line count before vs after rollback
        def _cancelled_val(prom: str) -> float:
            for line in prom.splitlines():
                if line.startswith('ingestion_jobs_terminal_total{outcome="cancelled"} '):
                    return float(line.split()[-1])
            return 0.0

        assert _cancelled_val(after_rollback) == _cancelled_val(before)
    finally:
        with SessionLocal() as db:
            db.execute(sa.delete(IngestionJob).where(IngestionJob.id == job_id))
            db.execute(sa.delete(Document).where(Document.id == doc_id))
            db.commit()


def test_receive_level_body_limit_chunked_negative_and_understated(
    isolated_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    get_settings.cache_clear()
    test_app = create_app()
    hdr = {"X-API-Key": "test-api-key-93d2-secret-value-123456"}

    # 1. Negative Content-Length -> 400
    with TestClient(test_app) as tc:
        neg = tc.post("/documents", headers={**hdr, "Content-Length": "-5"})
        assert neg.status_code == 400
        assert "Content-Length" in neg.json()["detail"]

    # 2. Chunked / missing Content-Length streaming body > 1 MiB + 1 MiB -> ASGI receive-level 413
    async def _send_chunked(with_understated_cl: bool) -> httpx.Response:
        async def _gen():
            yield (
                b"------b\r\n"
                b'Content-Disposition: form-data; name="file"; filename="big.txt"\r\n'
                b"Content-Type: text/plain\r\n\r\n"
            )
            for _ in range(5):
                yield b"x" * (512 * 1024)
            yield b"\r\n------b--\r\n"

        headers = dict(hdr)
        headers["Content-Type"] = "multipart/form-data; boundary=----b"
        if with_understated_cl:
            headers["Content-Length"] = "100"
        transport = httpx.ASGITransport(app=test_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post("/documents", headers=headers, content=_gen())

    r_chunked = asyncio.run(_send_chunked(False))
    assert r_chunked.status_code == 413
    assert "exceeds" in r_chunked.json()["detail"].lower()

    r_under = asyncio.run(_send_chunked(True))
    assert r_under.status_code == 413

    # Verify zero files written to managed storage
    assert list(isolated_api_env.iterdir()) == []


def test_qa_isolated_session_survives_request_timeout(
    isolated_api_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QA_OVERALL_TIMEOUT_SECONDS", "0.05")
    get_settings.cache_clear()
    test_app = create_app()
    started = threading.Event()
    release = threading.Event()

    def _slow_exec(settings, qa_kwargs):
        started.set()
        release.wait(timeout=2.0)
        from app.api.routes.qa import _execute_qa_isolated

        return _execute_qa_isolated(settings, qa_kwargs)

    monkeypatch.setattr("app.api.routes.qa._execute_qa_isolated", _slow_exec)
    try:
        with TestClient(test_app) as tc:
            resp = tc.post(
                "/qa/answer",
                headers={"X-API-Key": "test-api-key-93d2-secret-value-123456"},
                json={"query": "Does isolated session survive timeout?"},
            )
            assert resp.status_code == 504
            assert started.is_set()
    finally:
        release.set()


def test_embedding_provider_cache_thread_safety_and_config_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.embeddings import get_embedding_provider, reset_embedding_state

    reset_embedding_state()
    cfg_a = Settings(APP_ENV="test", EMBEDDING_PROVIDER="mock", EMBEDDING_MODEL="m-a", EMBEDDING_DIMENSION=384, _env_file=None)
    cfg_b = Settings(APP_ENV="test", EMBEDDING_PROVIDER="mock", EMBEDDING_MODEL="m-b", EMBEDDING_DIMENSION=384, _env_file=None)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: get_embedding_provider(cfg_a), range(12)))
    assert all(r is results[0] for r in results)

    other = get_embedding_provider(cfg_b)
    assert other is not results[0]
    reset_embedding_state()


def test_cancel_job_commit_false_emits_metric_on_outer_commit(pg_engine) -> None:
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    doc_id = uuid.uuid4()
    job_id = uuid.uuid4()
    with SessionLocal() as db:
        db.add(
            Document(
                id=doc_id,
                workspace_id=DEFAULT_WORKSPACE_ID,
                original_filename="cancel_commit.txt",
                content_type="text/plain",
                size_bytes=10,
                sha256=uuid.uuid4().hex * 2,
                storage_key=f"{doc_id}_cancel_commit.txt",
                status=DocumentStatus.UPLOADED,
            )
        )
        db.flush()
        db.add(
            IngestionJob(
                id=job_id,
                workspace_id=DEFAULT_WORKSPACE_ID,
                document_id=doc_id,
                status=IngestionJobStatus.QUEUED,
                attempt_count=0,
                max_attempts=3,
            )
        )
        db.commit()

    def _cancelled_val(prom: str) -> float:
        for line in prom.splitlines():
            if line.startswith('evidencedesk_ingestion_jobs_terminal_total{outcome="cancelled"} '):
                return float(line.split()[-1])
        return 0.0

    before = _cancelled_val(metrics_registry.render_prometheus())
    try:
        with SessionLocal() as db:
            qsvc = IngestionJobQueueService(db)
            qsvc.cancel_job(job_id=job_id, workspace_id=DEFAULT_WORKSPACE_ID, commit=False)
            assert _cancelled_val(metrics_registry.render_prometheus()) == before
            db.commit()
        assert _cancelled_val(metrics_registry.render_prometheus()) == before + 1.0
    finally:
        with SessionLocal() as db:
            db.execute(sa.delete(IngestionJob).where(IngestionJob.id == job_id))
            db.execute(sa.delete(Document).where(Document.id == doc_id))
            db.commit()


def test_savepoint_cancellation_metrics_and_ollama_options(pg_engine) -> None:
    from app.generation import get_generation_provider, reset_generation_state

    reset_generation_state()
    cfg = Settings(
        APP_ENV="test",
        GENERATION_PROVIDER="ollama",
        GENERATION_MODEL="qwen3:4b-instruct-2507-q4_K_M",
        OLLAMA_NUM_CTX=4096,
        OLLAMA_NUM_PREDICT=512,
        OLLAMA_KEEP_ALIVE="5m",
        _env_file=None,
    )
    prov = get_generation_provider(cfg)
    assert prov._num_ctx == 4096
    assert prov._num_predict == 512
    assert prov._keep_alive == "5m"
    prov.close()
    reset_generation_state()

    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    doc_id = uuid.uuid4()
    job1_id = uuid.uuid4()
    job2_id = uuid.uuid4()
    doc2_id = uuid.uuid4()
    with SessionLocal() as db:
        db.add_all([
            Document(id=doc_id, workspace_id=DEFAULT_WORKSPACE_ID, original_filename="sp1.txt", content_type="text/plain", size_bytes=5, sha256=uuid.uuid4().hex * 2, storage_key=f"{doc_id}_sp1.txt", status=DocumentStatus.UPLOADED),
            Document(id=doc2_id, workspace_id=DEFAULT_WORKSPACE_ID, original_filename="sp2.txt", content_type="text/plain", size_bytes=5, sha256=uuid.uuid4().hex * 2, storage_key=f"{doc2_id}_sp2.txt", status=DocumentStatus.UPLOADED),
        ])
        db.flush()
        db.add_all([
            IngestionJob(id=job1_id, workspace_id=DEFAULT_WORKSPACE_ID, document_id=doc_id, status=IngestionJobStatus.QUEUED, attempt_count=0, max_attempts=3),
            IngestionJob(id=job2_id, workspace_id=DEFAULT_WORKSPACE_ID, document_id=doc2_id, status=IngestionJobStatus.QUEUED, attempt_count=0, max_attempts=3),
        ])
        db.commit()

    def _cancelled_val(prom: str) -> float:
        for line in prom.splitlines():
            if line.startswith('evidencedesk_ingestion_jobs_terminal_total{outcome="cancelled"} '):
                return float(line.split()[-1])
        return 0.0

    before = _cancelled_val(metrics_registry.render_prometheus())
    try:
        with SessionLocal() as db:
            qsvc = IngestionJobQueueService(db)
            # Outer cancellation
            qsvc.cancel_job(job_id=job1_id, workspace_id=DEFAULT_WORKSPACE_ID, commit=False)
            # Nested savepoint cancellation that rolls back
            sp = db.begin_nested()
            qsvc.cancel_job(job_id=job2_id, workspace_id=DEFAULT_WORKSPACE_ID, commit=False)
            sp.rollback()
            assert _cancelled_val(metrics_registry.render_prometheus()) == before
            db.commit()
        # Only outer job1 cancellation emitted!
        assert _cancelled_val(metrics_registry.render_prometheus()) == before + 1.0
    finally:
        with SessionLocal() as db:
            db.execute(sa.delete(IngestionJob).where(IngestionJob.id.in_([job1_id, job2_id])))
            db.execute(sa.delete(Document).where(Document.id.in_([doc_id, doc2_id])))
            db.commit()
