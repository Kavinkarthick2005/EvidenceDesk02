"""Stage 9.2C Backend Reliability, Stale Recovery, Connection Lifecycle, and Tenant Hardening Tests."""

from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch
import uuid

import alembic.command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_db, get_db_session
from app.auth.crypto import generate_api_key
from app.auth.permissions import Scope, WorkspaceRole
from app.core.config import Settings, get_settings
from app.db.session import get_db as session_get_db, get_engine, get_session_factory, reset_db_state
from app.embeddings.mock import DeterministicMockEmbeddingProvider
from app.main import create_app
from app.models.api_key import APIKey
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.models.ingestion_job import IngestionJob
from app.models.user import User
from app.models.workspace import Workspace, WorkspaceMember
from app.services.chunk import ChunkPersistenceService
from app.services.document import DocumentService
from app.services.embedding import EmbeddingService
from app.services.exceptions import (
    ChunkPersistenceError,
    DocumentNotFoundError,
    DocumentValidationError,
    IngestionJobValidationError,
    IngestionPersistenceError,
    StaleJobRecoveryError,
)
from app.services.ingestion import IngestionService
from app.services.ingestion_queue import IngestionJobQueueService
from app.services.ingestion_worker import IngestionWorkerManager
from app.storage.local import LocalStorageService
from tests.conftest import get_isolated_test_database_url

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_INI_PATH = str(PROJECT_ROOT / "alembic.ini")


@pytest.fixture(scope="module")
def pg_hardening_env(tmp_path_factory: pytest.TempPathFactory) -> Generator[dict, None, None]:
    """Ensure evidencedesk_test is at 0008 and provide isolated engine + settings."""
    try:
        db_url = get_isolated_test_database_url()
        probe_engine = sa.create_engine(db_url, connect_args={"connect_timeout": 3})
        with probe_engine.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
        probe_engine.dispose()
    except Exception as exc:
        pytest.skip(f"Isolated PostgreSQL test database is not available: {exc}")

    cfg = Config(ALEMBIC_INI_PATH)
    cfg.set_main_option("sqlalchemy.url", db_url)
    alembic.command.upgrade(cfg, "head")

    storage_dir = tmp_path_factory.mktemp("hardening_storage")
    settings = Settings(
        DATABASE_URL=db_url,
        DOCUMENT_STORAGE_PATH=str(storage_dir),
        EMBEDDING_PROVIDER="mock",
        AUTH_ENABLED=True,
        APP_ENV="test",
        API_KEY="hardening-client-key",
        ADMIN_API_KEY="hardening-admin-key",
        _env_file=None,
    )
    engine = sa.create_engine(db_url)
    yield {"db_url": db_url, "engine": engine, "settings": settings, "storage_dir": storage_dir}

    with _session(engine) as session:
        session.execute(sa.text("DELETE FROM ingestion_jobs"))
        session.execute(sa.text("DELETE FROM chunk_embeddings"))
        session.execute(sa.text("DELETE FROM chunks"))
        session.execute(sa.text("DELETE FROM documents"))
        session.execute(sa.text("DELETE FROM api_keys"))
        session.execute(sa.text("DELETE FROM workspace_memberships"))
        session.execute(sa.text("DELETE FROM workspaces WHERE id != '00000000-0000-0000-0000-000000000002'"))
        session.execute(sa.text("DELETE FROM users WHERE id != '00000000-0000-0000-0000-000000000001'"))
        session.commit()
    engine.dispose()
    reset_db_state()


def _session(engine: sa.Engine) -> Session:
    return sessionmaker(bind=engine, expire_on_commit=False)()


def _clean_pg_tables(engine: sa.Engine) -> None:
    with _session(engine) as session:
        session.execute(sa.text("DELETE FROM ingestion_jobs"))
        session.execute(sa.text("DELETE FROM chunk_embeddings"))
        session.execute(sa.text("DELETE FROM chunks"))
        session.execute(sa.text("DELETE FROM documents"))
        session.execute(sa.text("DELETE FROM api_keys"))
        session.execute(sa.text("DELETE FROM workspace_memberships"))
        session.execute(sa.text("DELETE FROM workspaces WHERE id != '00000000-0000-0000-0000-000000000002'"))
        session.execute(sa.text("DELETE FROM users WHERE id != '00000000-0000-0000-0000-000000000001'"))
        session.commit()


# ==============================================================================
# Phase 2: Database Connection Lifecycle & Pool Reuse Tests
# ==============================================================================


class TestConnectionLifecycleAndPoolReuse:
    """Verify connection pooling, session cleanup, and rollback on background tasks."""

    def test_identical_settings_reuse_engine_and_session_factory(self) -> None:
        """Calling get_engine / get_session_factory with matching DATABASE_URL reuses one pool."""
        reset_db_state()
        try:
            s1 = Settings(DATABASE_URL="sqlite:///:memory:", _env_file=None)
            s2 = Settings(DATABASE_URL="sqlite:///:memory:", _env_file=None)
            e1 = get_engine(settings=s1)
            e2 = get_engine(settings=s2)
            assert e1 is e2

            f1 = get_session_factory(settings=s1)
            f2 = get_session_factory(settings=s2)
            assert f1 is f2
        finally:
            reset_db_state()

    def test_get_db_rolls_back_and_closes_on_exception(self) -> None:
        """Verify get_db explicitly rolls back and closes session when handler raises."""
        mock_session = MagicMock(spec=Session)
        mock_factory = MagicMock(return_value=mock_session)

        with patch("app.db.session.get_session_factory", return_value=mock_factory):
            gen = session_get_db()
            next(gen)
            with pytest.raises(RuntimeError, match="boom"):
                gen.throw(RuntimeError("boom"))
            assert mock_session.rollback.call_count == 1
            assert mock_session.close.call_count == 1

    def test_repeated_background_ingestion_reuses_single_engine_pool(
        self,
        pg_hardening_env: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Repeated durable worker executions must not leak engines or connections."""
        reset_db_state()
        engine: sa.Engine = pg_hardening_env["engine"]
        settings: Settings = pg_hardening_env["settings"]
        _clean_pg_tables(engine)

        ws = Workspace(id=uuid.uuid4(), slug=f"pool-{uuid.uuid4().hex[:6]}", name="Pool WS", is_active=True)
        storage = LocalStorageService(root_dir=settings.resolved_document_storage_path)

        doc_ids: list[uuid.UUID] = []
        with _session(engine) as session:
            session.add(ws)
            session.flush()
            q = IngestionJobQueueService(session)
            for idx in range(5):
                payload = f"# Pool Doc {idx}\n\nReliable connection pooling test {idx}.".encode()
                key = storage.save(payload, content_type="text/markdown", original_filename=f"pool_{idx}.md")
                doc = Document(
                    id=uuid.uuid4(),
                    workspace_id=ws.id,
                    original_filename=f"pool_{idx}.md",
                    content_type="text/markdown",
                    size_bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    storage_key=key,
                    status=DocumentStatus.UPLOADED,
                )
                session.add(doc)
                session.flush()
                q.enqueue_job(workspace_id=ws.id, document_id=doc.id, commit=False)
                doc_ids.append(doc.id)
            session.commit()

        from app.db import session as db_session_mod
        create_calls = 0
        orig_create = db_session_mod.create_db_engine

        def counting_create(*args, **kwargs):
            nonlocal create_calls
            create_calls += 1
            return orig_create(*args, **kwargs)

        try:
            worker = IngestionWorkerManager(settings=settings, storage=storage)
            with patch("app.db.session.create_db_engine", side_effect=counting_create):
                for _ in doc_ids:
                    snap = worker.process_next_job_once()
                    assert snap is not None

            assert create_calls == 1
            pooled_engine = get_engine(settings=settings)
            assert pooled_engine.pool.checkedout() == 0

            with _session(engine) as session:
                ready_count = session.execute(
                    sa.select(sa.func.count(Document.id)).where(
                        Document.workspace_id == ws.id,
                        Document.status == DocumentStatus.READY,
                    )
                ).scalar()
                assert ready_count == 5

                q = IngestionJobQueueService(session)
                doc0 = session.get(Document, doc_ids[0])
                assert doc0 is not None
                q.enqueue_job(workspace_id=ws.id, document_id=doc0.id, max_attempts=1, commit=True)

            crashing_worker = IngestionWorkerManager(
                settings=settings,
                storage=storage,
                fault_hook=lambda stage: (_ for _ in ()).throw(RuntimeError("simulated worker crash"))
                if stage == "before_chunks"
                else None,
            )
            with caplog.at_level(logging.ERROR):
                crashing_worker.process_next_job_once()
            assert "failed on attempt" in caplog.text and "RuntimeError" in caplog.text
            assert pooled_engine.pool.checkedout() == 0
        finally:
            reset_db_state()
            _clean_pg_tables(engine)


# ==============================================================================
# Phase 3: Stale Ingestion Recovery & CAS Fencing Tests
# ==============================================================================


class TestStartupRecoveryAndCASFencing:
    """Verify lifespan startup recovery, concurrent recovery, and CAS fencing."""

    def test_lifespan_startup_recovers_only_expired_leases(self, pg_hardening_env: dict) -> None:
        """Application startup transitions expired PROCESSING jobs to FAILED while preserving active ones."""
        reset_db_state()
        engine: sa.Engine = pg_hardening_env["engine"]
        settings: Settings = pg_hardening_env["settings"]
        _clean_pg_tables(engine)

        ws = Workspace(id=uuid.uuid4(), slug=f"rec-{uuid.uuid4().hex[:6]}", name="Rec WS", is_active=True)
        stale_id = uuid.uuid4()
        active_id = uuid.uuid4()

        with _session(engine) as session:
            session.add(ws)
            session.flush()
            session.add_all([
                Document(
                    id=stale_id,
                    workspace_id=ws.id,
                    original_filename="stale.md",
                    content_type="text/markdown",
                    size_bytes=10,
                    sha256="a" * 64,
                    storage_key=f"stale_{uuid.uuid4().hex}.md",
                    status=DocumentStatus.PROCESSING,
                ),
                Document(
                    id=active_id,
                    workspace_id=ws.id,
                    original_filename="active.md",
                    content_type="text/markdown",
                    size_bytes=10,
                    sha256="b" * 64,
                    storage_key=f"active_{uuid.uuid4().hex}.md",
                    status=DocumentStatus.PROCESSING,
                ),
            ])
            session.commit()
            stale_ts = datetime.now(timezone.utc) - timedelta(seconds=1200)
            active_ts = datetime.now(timezone.utc) - timedelta(seconds=30)
            session.execute(sa.update(Document).where(Document.id == stale_id).values(updated_at=stale_ts))
            session.execute(sa.update(Document).where(Document.id == active_id).values(updated_at=active_ts))
            session.commit()

        app = create_app()
        app.dependency_overrides[get_settings] = lambda: settings
        with TestClient(app):
            with _session(engine) as session:
                stale_doc = session.get(Document, stale_id)
                active_doc = session.get(Document, active_id)
                assert stale_doc is not None and stale_doc.status == DocumentStatus.FAILED
                assert active_doc is not None and active_doc.status == DocumentStatus.PROCESSING

        _clean_pg_tables(engine)

    def test_concurrent_recovery_and_cas_prevents_stale_overwrite(self, pg_hardening_env: dict) -> None:
        """Stale worker whose lease was superseded cannot overwrite newer READY chunks/embeddings/status."""
        engine: sa.Engine = pg_hardening_env["engine"]
        settings: Settings = pg_hardening_env["settings"]
        _clean_pg_tables(engine)

        ws = Workspace(id=uuid.uuid4(), slug=f"cas-{uuid.uuid4().hex[:6]}", name="CAS WS", is_active=True)
        storage = LocalStorageService(root_dir=settings.resolved_document_storage_path)
        payload = b"# Newer Content\n\nAuthoritative content from worker 2."
        key = storage.save(payload, content_type="text/markdown", original_filename="cas.md")

        doc_id = uuid.uuid4()
        with _session(engine) as session:
            session.add(ws)
            session.flush()
            session.add(
                Document(
                    id=doc_id,
                    workspace_id=ws.id,
                    original_filename="cas.md",
                    content_type="text/markdown",
                    size_bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    storage_key=key,
                    status=DocumentStatus.UPLOADED,
                )
            )
            session.commit()

        # Worker 1 claims doc and receives stale claim_timestamp
        with _session(engine) as s1:
            svc1 = IngestionService(db=s1, settings=settings)
            claimed = svc1.claim_document_for_processing(doc_id, workspace_id=ws.id)
            stale_claim_ts = claimed.updated_at

        # Concurrent recovery attempts when lease is aged
        with _session(engine) as s_age:
            s_age.execute(
                sa.update(Document)
                .where(Document.id == doc_id)
                .values(updated_at=datetime.now(timezone.utc) - timedelta(seconds=1200))
            )
            s_age.commit()

        def _recover_worker() -> list[uuid.UUID]:
            with _session(engine) as s_rec:
                return IngestionService(db=s_rec, settings=settings).recover_stale_jobs(
                    lease_timeout_seconds=600.0
                )

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda _: _recover_worker(), range(3)))
        recovered_flat = [item for sub in results for item in sub]
        assert recovered_flat == [doc_id]

        # Worker 2 retries and completes READY with newer chunks
        with _session(engine) as s2:
            res2 = IngestionService(db=s2, settings=settings).ingest_document(doc_id, workspace_id=ws.id)
            assert res2.status == DocumentStatus.READY

        # Now stale Worker 1 attempts to commit READY using expired stale_claim_ts
        with _session(engine) as s_stale:
            stale_svc = IngestionService(db=s_stale, settings=settings)
            stale_doc = s_stale.get(Document, doc_id)
            assert stale_doc is not None
            with pytest.raises(IngestionPersistenceError, match="lease expired or superseded"):
                stale_svc._mark_status(stale_doc, DocumentStatus.READY, expected_updated_at=stale_claim_ts)

        # Also validate non-positive lease rejection
        with _session(engine) as s_bad:
            with pytest.raises(StaleJobRecoveryError, match="must be positive"):
                IngestionService(db=s_bad, settings=settings).recover_stale_jobs(lease_timeout_seconds=0)

        _clean_pg_tables(engine)


# ==============================================================================
# Phase 4 & 5: Background Worker Tenant Isolation & Security Reconciliation
# ==============================================================================


class TestWorkerIsolationAndSecurityReconciliation:
    """Adversarial verification of worker tenant isolation and full auth/security matrix."""

    def test_missing_or_mismatched_workspace_fails_closed(self, pg_hardening_env: dict) -> None:
        """Missing or mismatched workspace_id fails closed across Document/Ingestion/Chunk/Embedding services."""
        engine: sa.Engine = pg_hardening_env["engine"]
        settings: Settings = pg_hardening_env["settings"]
        _clean_pg_tables(engine)

        ws_a = Workspace(id=uuid.uuid4(), slug=f"iso-a-{uuid.uuid4().hex[:6]}", name="WS A", is_active=True)
        ws_b = Workspace(id=uuid.uuid4(), slug=f"iso-b-{uuid.uuid4().hex[:6]}", name="WS B", is_active=True)
        storage = LocalStorageService(root_dir=settings.resolved_document_storage_path)
        payload = b"# Tenant B Secret\n\nConfidential tenant B payload."
        key = storage.save(payload, content_type="text/markdown", original_filename="b.md")
        doc_b_id = uuid.uuid4()

        with _session(engine) as session:
            session.add_all([ws_a, ws_b])
            session.flush()
            session.add(
                Document(
                    id=doc_b_id,
                    workspace_id=ws_b.id,
                    original_filename="b.md",
                    content_type="text/markdown",
                    size_bytes=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    storage_key=key,
                    status=DocumentStatus.UPLOADED,
                )
            )
            session.commit()

        # 1. DocumentService rejects None workspace_id
        with _session(engine) as session:
            doc_svc = DocumentService(db=session, storage=storage, settings=settings)
            with pytest.raises(DocumentValidationError, match="workspace_id is required"):
                doc_svc.create_document(b"hello", "a.txt", "text/plain", workspace_id=None)  # type: ignore[arg-type]
            with pytest.raises(DocumentValidationError, match="workspace_id is required"):
                doc_svc.list_documents(workspace_id=None)  # type: ignore[arg-type]

        # 2. Durable queue rejects None or cross-workspace ws_a enqueue attempts
        with _session(engine) as session:
            q_svc = IngestionJobQueueService(session)
            with pytest.raises(IngestionJobValidationError, match="workspace_id is required"):
                q_svc.enqueue_job(workspace_id=None, document_id=doc_b_id)  # type: ignore[arg-type]
            with pytest.raises(DocumentNotFoundError):
                q_svc.enqueue_job(workspace_id=ws_a.id, document_id=doc_b_id)
            doc_b = session.get(Document, doc_b_id)
            assert doc_b is not None and doc_b.status == DocumentStatus.UPLOADED
            assert session.query(Chunk).filter(Chunk.document_id == doc_b_id).count() == 0

        # 3. IngestionService, ChunkPersistenceService, EmbeddingService reject cross-workspace ws_a
        with _session(engine) as session:
            ing_svc = IngestionService(db=session, storage=storage, settings=settings)
            with pytest.raises(DocumentNotFoundError):
                ing_svc.claim_document_for_processing(doc_b_id, workspace_id=ws_a.id)
            with pytest.raises(DocumentNotFoundError):
                ing_svc.ingest_document(doc_b_id, workspace_id=ws_a.id)

            chunk_svc = ChunkPersistenceService(session)
            with pytest.raises(DocumentNotFoundError):
                chunk_svc.store_chunks(
                    doc_b_id,
                    [
                        {
                            "id": uuid.uuid4(),
                            "chunk_index": 0,
                            "text": "Injected chunk",
                            "token_count": 2,
                            "character_count": 14,
                            "start_char_offset": 0,
                            "end_char_offset": 14,
                        }
                    ],
                    workspace_id=ws_a.id,
                )

            emb_svc = EmbeddingService(session, provider=DeterministicMockEmbeddingProvider(), settings=settings)
            fake_chunk = Chunk(
                id=uuid.uuid4(),
                document_id=doc_b_id,
                workspace_id=ws_a.id,  # mismatched!
                chunk_index=0,
                text="Mismatch",
                token_count=1,
                character_count=8,
                start_char_offset=0,
                end_char_offset=8,
            )
            with pytest.raises(ChunkPersistenceError, match="Cross-workspace embedding mismatch"):
                emb_svc.store_embeddings(doc_b_id, [fake_chunk], [[0.0] * 384], workspace_id=ws_b.id)

        _clean_pg_tables(engine)

    def test_full_security_matrix_and_concurrent_tenant_ingestion(self, pg_hardening_env: dict) -> None:
        """Verify expired/revoked keys, cross-workspace retry 404, admin 403, and concurrent tenant ingestion."""
        reset_db_state()
        engine: sa.Engine = pg_hardening_env["engine"]
        settings: Settings = pg_hardening_env["settings"]
        _clean_pg_tables(engine)

        ws_a = Workspace(id=uuid.uuid4(), slug=f"sec-a-{uuid.uuid4().hex[:6]}", name="Sec A", is_active=True)
        ws_b = Workspace(id=uuid.uuid4(), slug=f"sec-b-{uuid.uuid4().hex[:6]}", name="Sec B", is_active=True)
        alice = User(id=uuid.uuid4(), email=f"alice-{uuid.uuid4().hex[:6]}@test.local", display_name="Alice", is_active=True)
        bob = User(id=uuid.uuid4(), email=f"bob-{uuid.uuid4().hex[:6]}@test.local", display_name="Bob", is_active=True)

        alice_key, a_pref, a_hash = generate_api_key("test")
        bob_key, b_pref, b_hash = generate_api_key("test")
        expired_key, e_pref, e_hash = generate_api_key("test")
        revoked_key, r_pref, r_hash = generate_api_key("test")

        with _session(engine) as session:
            session.add_all([ws_a, ws_b, alice, bob])
            session.flush()
            session.add_all([
                WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_a.id, user_id=alice.id, role=WorkspaceRole.MEMBER.value, is_active=True),
                WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_b.id, user_id=bob.id, role=WorkspaceRole.MEMBER.value, is_active=True),
            ])
            session.flush()
            scopes = [Scope.DOCUMENTS_READ.value, Scope.DOCUMENTS_WRITE.value, Scope.DOCUMENTS_DELETE.value, Scope.QA_ANSWER.value]
            session.add_all([
                APIKey(id=uuid.uuid4(), name="Alice Active", key_prefix=a_pref, hashed_secret=a_hash, user_id=alice.id, workspace_id=ws_a.id, scopes=scopes, is_active=True),
                APIKey(id=uuid.uuid4(), name="Bob Active", key_prefix=b_pref, hashed_secret=b_hash, user_id=bob.id, workspace_id=ws_b.id, scopes=scopes, is_active=True),
                APIKey(
                    id=uuid.uuid4(),
                    name="Alice Expired",
                    key_prefix=e_pref,
                    hashed_secret=e_hash,
                    user_id=alice.id,
                    workspace_id=ws_a.id,
                    scopes=scopes,
                    is_active=True,
                    expires_at=datetime.now(timezone.utc) - timedelta(hours=1),
                ),
                APIKey(id=uuid.uuid4(), name="Alice Revoked", key_prefix=r_pref, hashed_secret=r_hash, user_id=alice.id, workspace_id=ws_a.id, scopes=scopes, is_active=False),
            ])
            session.commit()

        app = create_app()
        app.dependency_overrides[get_settings] = lambda: settings

        def _override_db():
            with _session(engine) as s:
                yield s

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_db_session] = _override_db

        with TestClient(app) as client:
            # 1. Missing, invalid, expired, and revoked keys -> 401
            assert client.get("/documents").status_code == 401
            assert client.get("/documents", headers={"X-API-Key": "ed_test_00000000_invalidsecret"}).status_code == 401
            assert client.get("/documents", headers={"X-API-Key": expired_key}).status_code == 401
            assert client.get("/documents", headers={"X-API-Key": revoked_key}).status_code == 401

            # 2. Unauthorized administrative route -> 403
            assert client.get("/evaluation/runs", headers={"X-API-Key": alice_key}).status_code == 403

            # 3. Concurrent tenant uploads + background auto_ingest
            def _upload_for(key: str, fname: str, text: bytes) -> str:
                r = client.post(
                    "/documents",
                    files={"file": (fname, text, "text/markdown")},
                    headers={"X-API-Key": key},
                )
                assert r.status_code == 201
                return r.json()["id"]

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_a = pool.submit(_upload_for, alice_key, "alpha.md", b"# Alpha\n\nAlpha concurrent document.")
                fut_b = pool.submit(_upload_for, bob_key, "beta.md", b"# Beta\n\nBeta concurrent document.")
                doc_a_id = fut_a.result()
                doc_b_id = fut_b.result()

            # 4. Cross-workspace manual ingestion retry -> 404
            cross_retry = client.post(f"/documents/{doc_b_id}/ingest", headers={"X-API-Key": alice_key})
            assert cross_retry.status_code == 404

            # 5. Wait for durable worker completion & verify strictly isolated chunks & embeddings
            import time as _time
            deadline = _time.monotonic() + 10.0
            while _time.monotonic() < deadline:
                r_a = client.get(f"/documents/{doc_a_id}", headers={"X-API-Key": alice_key})
                r_b = client.get(f"/documents/{doc_b_id}", headers={"X-API-Key": bob_key})
                if r_a.json().get("status") == "ready" and r_b.json().get("status") == "ready":
                    break
                _time.sleep(0.05)

            with _session(engine) as session:
                da = session.get(Document, uuid.UUID(doc_a_id))
                db_doc = session.get(Document, uuid.UUID(doc_b_id))
                assert da is not None and da.workspace_id == ws_a.id and da.status == DocumentStatus.READY
                assert db_doc is not None and db_doc.workspace_id == ws_b.id and db_doc.status == DocumentStatus.READY
                for chunk in session.query(Chunk).filter(Chunk.document_id == da.id).all():
                    assert chunk.workspace_id == ws_a.id
                for emb in session.query(ChunkEmbedding).filter(ChunkEmbedding.document_id == db_doc.id).all():
                    assert emb.workspace_id == ws_b.id

        _clean_pg_tables(engine)
        reset_db_state()
