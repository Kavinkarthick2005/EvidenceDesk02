"""Stage 9.3D.1 Observability, Structured Logging, Metrics, and Production Privilege Validation Tests."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import io
import json
import logging
from pathlib import Path
import threading
import uuid

import alembic.command
from alembic.config import Config
from fastapi import APIRouter
from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.auth.crypto import generate_api_key
from app.auth.permissions import GLOBAL_SUPERUSER_SCOPES, ROLE_PERMISSIONS, WorkspaceRole
from app.core.config import Settings, get_settings
from app.core.logging import (
    RequestIDFilter,
    StructuredJSONFormatter,
    configure_logging,
    ingestion_log_context,
    sanitize_log_value,
)
from app.core.metrics import _Counter, metrics_registry
from app.db.roles import RoleProvisioningError, verify_runtime_database_privileges
from app.db.session import get_engine, reset_db_state
from app.embeddings.exceptions import EmbeddingInferenceError
from app.embeddings.mock import DeterministicMockEmbeddingProvider
from app.main import create_app
from app.models.api_key import APIKey
from app.models.document import Document, DocumentStatus
from app.models.ingestion_job import IngestionJob, IngestionJobStatus
from app.models.user import DEFAULT_SYSTEM_USER_ID, User
from app.models.workspace import DEFAULT_WORKSPACE_ID, Workspace, WorkspaceMember
from app.services.document import DocumentService
from app.services.ingestion_queue import IngestionJobQueueService
from app.services.ingestion_worker import ClaimedJobSnapshot, IngestionWorkerManager
from app.storage.local import LocalStorageService
from tests.conftest import get_isolated_test_database_url

ALEMBIC_INI_PATH = Path(__file__).resolve().parents[3] / "alembic.ini"


@pytest.fixture(scope="module")
def pg_url() -> str:
    url = get_isolated_test_database_url()
    assert (sa.engine.make_url(url).database or "").endswith("_test")
    return url


@pytest.fixture(scope="module")
def pg_engine(pg_url: str):
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", pg_url)
    alembic.command.upgrade(cfg, "head")
    eng = sa.create_engine(pg_url, pool_pre_ping=True, pool_size=8, max_overflow=8)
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
        s.execute(sa.text("ALTER TABLE audit_logs DISABLE TRIGGER trg_audit_logs_prevent_update_delete"))
        s.execute(sa.text("DELETE FROM audit_logs"))
        s.execute(sa.text("ALTER TABLE audit_logs ENABLE TRIGGER trg_audit_logs_prevent_update_delete"))
        s.execute(sa.text("DELETE FROM api_keys"))
        s.execute(sa.text("DELETE FROM workspace_memberships WHERE workspace_id != :dw"), {"dw": DEFAULT_WORKSPACE_ID})
        s.execute(sa.text("DELETE FROM workspaces WHERE id != :dw"), {"dw": DEFAULT_WORKSPACE_ID})
        s.execute(sa.text("DELETE FROM users WHERE id != :su"), {"su": DEFAULT_SYSTEM_USER_ID})
        s.commit()


@pytest.fixture
def obs_env(tmp_path: Path, pg_url: str, pg_engine):
    reset_db_state()
    metrics_registry.reset()
    _clean_pg(pg_engine)
    storage_dir = tmp_path / "obs_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        DATABASE_URL=pg_url,
        DOCUMENT_STORAGE_PATH=str(storage_dir),
        EMBEDDING_PROVIDER="mock",
        GENERATION_PROVIDER="mock",
        APP_ENV="test",
        AUTH_ENABLED=True,
        AUTH_MODE="database",
        ALLOW_LEGACY_STATIC_KEYS=False,
        METRICS_ENABLED=True,
        METRICS_ENDPOINT_ENABLED=True,
        METRICS_QUEUE_CACHE_TTL_SECONDS=0.0,
        INGESTION_WORKER_ENABLED=False,
    )
    yield settings, pg_engine, storage_dir
    reset_db_state()
    metrics_registry.reset()


# ----------------------------------------------------------------------
# 1. Structured logging, sanitization, correlation, and cardinality
# ----------------------------------------------------------------------


def test_structured_json_logging_redaction_and_correlation() -> None:
    """Verify JSON log fields, log-injection stripping, secret masking, and job correlation."""
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(StructuredJSONFormatter())
    handler.addFilter(RequestIDFilter())

    test_logger = logging.getLogger("evidencedesk.test.obs")
    test_logger.handlers = [handler]
    test_logger.propagate = False
    test_logger.setLevel(logging.INFO)

    # Secret patterns + control-char injection stripped cleanly
    raw = "bad\nforged_line\red_live_SuperSecretKey12345 postgresql+psycopg://u:MySecretPw@host:5433/db"
    cleaned = sanitize_log_value(raw)
    assert "\n" not in cleaned and "\r" not in cleaned
    assert "SuperSecretKey12345" not in cleaned
    assert "MySecretPw" not in cleaned
    assert "[REDACTED_API_KEY]" in cleaned

    with ingestion_log_context(
        job_id="job-123",
        document_id="doc-456",
        attempt_number=2,
        workspace_id="ws-789",
    ):
        test_logger.info(
            "Worker step failed: %s",
            raw,
            extra={"event": "ingestion.test", "error_code": "test_err", "duration_ms": 12.3456},
        )

    parsed = json.loads(buf.getvalue().strip())
    assert parsed["timestamp"].endswith("Z")
    assert parsed["level"] == "INFO"
    assert parsed["event"] == "ingestion.test"
    assert parsed["job_id"] == "job-123"
    assert parsed["document_id"] == "doc-456"
    assert parsed["attempt_number"] == 2
    assert parsed["workspace_id"] == "ws-789"
    assert parsed["error_code"] == "test_err"
    assert parsed["duration_ms"] == 12.346
    assert "SuperSecretKey12345" not in parsed["message"]
    assert "MySecretPw" not in parsed["message"]

    # Idempotent configure_logging does not accumulate duplicate RequestIDFilter instances
    configure_logging(log_level="INFO", log_format="text", app_env="development")
    configure_logging(log_level="INFO", log_format="text", app_env="development")
    root_filters = [f for f in logging.getLogger().filters if isinstance(f, RequestIDFilter)]
    assert len(root_filters) == 1


def test_bounded_metric_cardinality_and_no_high_cardinality_labels() -> None:
    """Verify per-metric series cap and absence of ID labels in registry."""
    c = _Counter("test_bounded_counter", "Bounded test counter.", ("kind",))
    for idx in range(300):
        c.inc(kind=f"k_{idx}")
    assert len(c._values) == 256

    forbidden_labels = {"request_id", "document_id", "job_id", "workspace_id", "api_key_id", "user_id"}
    for m in metrics_registry._all_metrics():
        assert forbidden_labels.isdisjoint(set(m.label_names)), f"High-cardinality label on {m.name}"


# ----------------------------------------------------------------------
# 2. HTTP metrics, route normalization, auth/authz, and /metrics security
# ----------------------------------------------------------------------


def test_http_metrics_route_normalization_exception_cleanup_and_metrics_auth(obs_env) -> None:
    """Verify normalized route labels, exact counting, in-flight cleanup, and /metrics superuser policy."""
    settings, engine, _ = obs_env
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    with SessionLocal() as db:
        ws = Workspace(id=uuid.uuid4(), name="Obs WS", slug=f"obs-{uuid.uuid4().hex[:6]}", is_active=True)
        su = User(id=uuid.uuid4(), display_name="Obs SU", is_active=True, is_superuser=True)
        non_su = User(id=uuid.uuid4(), display_name="Obs Owner", is_active=True, is_superuser=False)
        db.add_all([ws, su, non_su])
        db.flush()
        db.add_all([
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws.id, user_id=su.id, role=WorkspaceRole.OWNER.value, is_active=True),
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws.id, user_id=non_su.id, role=WorkspaceRole.OWNER.value, is_active=True),
        ])
        db.flush()
        raw_su, psu, hsu = generate_api_key(env="test", name="SU")
        raw_owner, pown, hown = generate_api_key(env="test", name="Owner")
        db.add_all([
            APIKey(id=uuid.uuid4(), user_id=su.id, workspace_id=ws.id, key_prefix=psu, hashed_secret=hsu, name="SU", scopes=sorted(GLOBAL_SUPERUSER_SCOPES), is_active=True),
            APIKey(id=uuid.uuid4(), user_id=non_su.id, workspace_id=ws.id, key_prefix=pown, hashed_secret=hown, name="Owner", scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]), is_active=True),
        ])
        db.commit()

    app = create_app()
    crash_router = APIRouter()

    @crash_router.get("/test/obs-crash")
    def _crash() -> None:
        raise RuntimeError("boom_secret")

    app.include_router(crash_router)
    app.dependency_overrides[get_settings] = lambda: settings

    with TestClient(app, raise_server_exceptions=False) as client:
        # 1. Missing/invalid credentials & workspace-scoped denial on /metrics
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"X-API-Key": "ed_test_invalid_0000000000"}).status_code == 401
        assert client.get("/metrics", headers={"X-API-Key": raw_owner}).status_code == 403

        # 2. Normalized route template on dynamic UUID path (no UUID in metric label)
        doc_uuid = uuid.uuid4()
        assert client.get(f"/documents/{doc_uuid}", headers={"X-API-Key": raw_owner}).status_code == 404
        assert client.get("/test/obs-crash").status_code == 500
        assert metrics_registry.http_requests_in_flight.get() == 0.0

        # 3. Superuser scrapes /metrics cleanly
        m_resp = client.get("/metrics", headers={"X-API-Key": raw_su})
        assert m_resp.status_code == 200
        body = m_resp.text
        assert str(doc_uuid) not in body
        assert "/documents/{document_id}" in body
        assert 'evidencedesk_auth_failures_total{reason="missing_credentials"} 1' in body
        assert 'evidencedesk_auth_failures_total{reason="invalid_credentials"} 1' in body
        assert 'evidencedesk_authz_denials_total{scope="system:admin"} 1' in body
        assert "evidencedesk_db_readiness_status 1" in body
        assert "evidencedesk_storage_disk_available_bytes" in body
        assert str(settings.resolved_document_storage_path) not in body

        # 4. Production default disables /metrics (404)
        prod_default = settings.model_copy(update={"APP_ENV": "production", "METRICS_ENDPOINT_ENABLED": None, "EXPECTED_ALEMBIC_REVISION": "0011_protect_audit_logs"})
        app.dependency_overrides[get_settings] = lambda: prod_default
        assert client.get("/metrics", headers={"X-API-Key": raw_su}).status_code == 404

    assert metrics_registry.http_requests_in_flight.get() == 0.0


# ----------------------------------------------------------------------
# 3. Durable queue, worker lifecycle, and RAG pipeline metrics
# ----------------------------------------------------------------------


class _FailingEmbedder(DeterministicMockEmbeddingProvider):
    def embed_texts(self, texts):
        raise EmbeddingInferenceError("transient mock failure")


def test_durable_ingestion_queue_and_rag_metrics_postgresql(obs_env) -> None:
    """Verify queue depth, restart persistence, ingestion outcomes, lease recovery, stale rejection, and QA metrics."""
    settings, engine, storage_dir = obs_env
    storage = LocalStorageService(root_dir=storage_dir)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    with SessionLocal() as db:
        ws = Workspace(id=uuid.uuid4(), name="RAG Obs", slug=f"ragobs-{uuid.uuid4().hex[:6]}", is_active=True)
        user = User(id=uuid.uuid4(), display_name="RAG User", is_active=True, is_superuser=True)
        db.add_all([ws, user])
        db.flush()
        db.add(WorkspaceMember(id=uuid.uuid4(), workspace_id=ws.id, user_id=user.id, role=WorkspaceRole.OWNER.value, is_active=True))
        db.flush()
        raw_key, kp, kh = generate_api_key(env="test", name="RAGKey")
        db.add(APIKey(id=uuid.uuid4(), user_id=user.id, workspace_id=ws.id, key_prefix=kp, hashed_secret=kh, name="RAGKey", scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]), is_active=True))
        db.flush()
        doc_ok = DocumentService(db=db, storage=storage, settings=settings).create_document(
            b"# Telemetry Spec\n\nOperating temp is -10C to +50C.",
            "spec.md",
            "text/markdown",
            workspace_id=ws.id,
            enqueue_job=True,
        )
        doc_fail = DocumentService(db=db, storage=storage, settings=settings).create_document(
            b"# Transient Fail\n\nBody.",
            "fail.md",
            "text/markdown",
            workspace_id=ws.id,
            enqueue_job=True,
        )
        doc_ok_id, doc_fail_id, ws_id = doc_ok.id, doc_fail.id, ws.id
        db.commit()

    # Queue depth snapshot reflects 2 persisted queued jobs even after resetting in-memory registry ("restart")
    metrics_registry.reset()
    with SessionLocal() as db:
        metrics_registry.refresh_cached_snapshots(settings, db_session=db)
    assert metrics_registry.ingestion_queue_jobs.get(status="queued") == 2.0

    # Process doc_ok to completion
    w_ok = IngestionWorkerManager(settings=settings, storage=storage)
    snap_ok = w_ok.process_next_job_once()
    assert snap_ok is not None and snap_ok.document_id == doc_ok_id
    assert metrics_registry.ingestion_attempts_total.get(outcome="succeeded") == 1.0
    assert metrics_registry.ingestion_jobs_terminal_total.get(outcome="succeeded") == 1.0
    assert metrics_registry.ingestion_active_workers.get() == 0.0
    assert metrics_registry.rag_stage_duration_seconds.get_count(stage="parse") == 1
    assert metrics_registry.rag_stage_duration_seconds.get_count(stage="chunk") == 1
    assert metrics_registry.rag_stage_duration_seconds.get_count(stage="embed") == 1

    # Stale attempt rejection metric
    stale_snap = ClaimedJobSnapshot(
        job_id=snap_ok.job_id,
        workspace_id=ws_id,
        document_id=doc_ok_id,
        attempt_token=uuid.uuid4(),
        attempt_count=1,
        max_attempts=3,
        lease_seconds=60.0,
    )
    with pytest.raises(Exception):
        w_ok._finalize_fenced_success(stale_snap, None, [], threading.Event())
    assert metrics_registry.ingestion_stale_rejections_total.get() >= 1.0

    # Retry scheduling metric on transient failure
    w_fail = IngestionWorkerManager(
        settings=settings.model_copy(update={"INGESTION_RETRY_BASE_DELAY_SECONDS": 0.1}),
        storage=storage,
        embedding_provider=_FailingEmbedder(),
    )
    assert w_fail.process_next_job_once() is not None
    assert metrics_registry.ingestion_attempts_total.get(outcome="failed_transient") == 1.0
    assert metrics_registry.ingestion_retries_scheduled_total.get() == 1.0

    # Expired lease recovery metric
    with SessionLocal() as db:
        db.execute(
            sa.update(IngestionJob)
            .where(IngestionJob.document_id == doc_fail_id)
            .values(
                status=IngestionJobStatus.RUNNING,
                attempt_token=uuid.uuid4(),
                worker_id="dead-worker",
                lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=5),
            )
        )
        db.commit()
        rec = IngestionJobQueueService(db).recover_expired_leases()
        assert len(rec) == 1
    assert metrics_registry.ingestion_leases_expired_total.get() == 1.0
    assert metrics_registry.ingestion_jobs_recovered_total.get() == 1.0

    # QA pipeline metrics (answered + abstained)
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as client:
        r_ans = client.post("/qa/answer", headers={"X-API-Key": raw_key}, json={"query": "What is the operating temp?"})
        assert r_ans.status_code == 200 and r_ans.json()["is_abstained"] is False
        r_abs = client.post("/qa/answer", headers={"X-API-Key": raw_key}, json={"query": "Unrelated?", "score_threshold": 0.5})
        assert r_abs.status_code == 200 and r_abs.json()["is_abstained"] is True

    assert metrics_registry.qa_requests_total.get(outcome="answered", abstention_reason="none") == 1.0
    assert metrics_registry.qa_requests_total.get(outcome="abstained", abstention_reason="no_evidence_found") == 1.0
    assert metrics_registry.rag_stage_duration_seconds.get_count(stage="qa_total") == 2
    assert metrics_registry.rag_stage_duration_seconds.get_count(stage="generate") == 1
    assert metrics_registry.rag_stage_duration_seconds.get_count(stage="citation_validate") == 1

    # DB outage handling in refresh_cached_snapshots does not raise and sets readiness=0
    bad_sess = type("BrokenSess", (), {"get_bind": lambda self: (_ for _ in ()).throw(RuntimeError("db down"))})()
    metrics_registry.refresh_cached_snapshots(settings, db_session=bad_sess)
    assert metrics_registry.db_readiness_status.get() == 0.0
    assert get_engine(settings=settings).pool.checkedout() == 0


# ----------------------------------------------------------------------
# 4. Production runtime PostgreSQL privilege inspection
# ----------------------------------------------------------------------


def test_production_runtime_privilege_inspection(pg_url: str, pg_engine) -> None:
    """Verify verify_runtime_database_privileges rejects superuser/owner roles even on *_test DB URLs."""
    from app.db.roles import provision_database_roles

    # Provision least-privilege ed_runtime_test on evidencedesk_test and verify it passes
    _res, _mig_url, run_url = provision_database_roles(
        admin_url=pg_url,
        migrator_role="ed_migrator_test",
        runtime_role="ed_runtime_test",
        test_only=True,
        rotate_passwords=True,
    )
    test_prod = Settings(
        APP_ENV="production",
        AUTH_MODE="database",
        DATABASE_URL=run_url,
        EXPECTED_ALEMBIC_REVISION="0011_protect_audit_logs",
        _env_file=None,
    )
    verify_runtime_database_privileges(test_prod)

    # Admin/superuser role (`evidencedesk`) must fail closed EVEN on *_test (no suffix bypass!)
    unsafe_test_settings = Settings.model_construct(APP_ENV="production", DATABASE_URL=pg_url)
    with pytest.raises(RoleProvisioningError, match="elevated attributes"):
        verify_runtime_database_privileges(unsafe_test_settings)

    # Against `postgres` (owned/superuser by `evidencedesk`), inspection catches superuser flags!
    pg_admin_postgres = sa.engine.make_url(pg_url).set(database="postgres").render_as_string(hide_password=False)
    unsafe_settings = Settings.model_construct(APP_ENV="production", DATABASE_URL=pg_admin_postgres)
    with pytest.raises(RoleProvisioningError, match="elevated attributes"):
        verify_runtime_database_privileges(unsafe_settings)
