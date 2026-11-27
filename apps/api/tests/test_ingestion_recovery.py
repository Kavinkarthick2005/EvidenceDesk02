"""Tests for durable job-state controls, atomic document claiming, and test database isolation."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.embeddings.mock import DeterministicMockEmbeddingProvider
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.services.embedding import EmbeddingService
from app.services.exceptions import (
    DocumentBusyError,
    DocumentNotFoundError,
)
from app.services.ingestion import IngestionService
from app.storage.local import LocalStorageService
from tests.conftest import get_isolated_test_database_url


class TestDatabaseIsolationGuard:
    """Verify test fixtures and helpers strictly reject non-test databases."""

    def test_guard_rejects_evidencedesk(self) -> None:
        """Attempting to use primary 'evidencedesk' triggers a fatal security violation."""
        with patch.dict(
            "os.environ",
            {"TEST_DATABASE_URL": "postgresql+psycopg://user:pass@localhost:5432/evidencedesk"},
            clear=True,
        ):
            with pytest.raises(RuntimeError, match="CRITICAL SAFETY VIOLATION.*evidencedesk"):
                get_isolated_test_database_url()

    def test_guard_rejects_evidencedesk_eval(self) -> None:
        """Attempting to use 'evidencedesk_eval' triggers a fatal security violation."""
        with patch.dict(
            "os.environ",
            {"TEST_DATABASE_URL": "postgresql+psycopg://user:pass@localhost:5432/evidencedesk_eval"},
            clear=True,
        ):
            with pytest.raises(RuntimeError, match="CRITICAL SAFETY VIOLATION.*evidencedesk_eval"):
                get_isolated_test_database_url()

    def test_guard_rejects_non_test_database_name(self) -> None:
        """Databases not ending with '_test' are rejected."""
        with patch.dict(
            "os.environ",
            {"TEST_DATABASE_URL": "postgresql+psycopg://user:pass@localhost:5432/production_app"},
            clear=True,
        ):
            with pytest.raises(RuntimeError, match="must end with '_test'"):
                get_isolated_test_database_url()

    def test_guard_rejects_empty_configuration(self) -> None:
        """When neither TEST_DATABASE_URL nor DATABASE_URL is set, fails closed."""
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(RuntimeError, match="require an explicitly configured isolated test database"):
                get_isolated_test_database_url()

    def test_guard_accepts_valid_test_database(self) -> None:
        """Databases ending in '_test' (e.g. evidencedesk_test) are accepted."""
        valid_url = "postgresql+psycopg://evidencedesk:secret@127.0.0.1:5432/evidencedesk_test"
        with patch.dict("os.environ", {"TEST_DATABASE_URL": valid_url}, clear=True):
            assert get_isolated_test_database_url() == valid_url


@pytest.fixture
def isolated_pg_session(
    tmp_path: Path,
) -> tuple[Session, IngestionService, LocalStorageService, Settings]:
    """Provide a transactional savepoint session on evidencedesk_test guaranteeing 0 persistent records."""
    try:
        test_url = get_isolated_test_database_url()
        engine = sa.create_engine(test_url, connect_args={"connect_timeout": 2})
        with engine.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
    except Exception as err:
        pytest.skip(f"Isolated PostgreSQL test database is not available: {err}")

    import alembic.command
    from alembic.config import Config
    project_root = Path(__file__).resolve().parents[3]
    alembic_cfg = Config(str(project_root / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", test_url)
    alembic.command.upgrade(alembic_cfg, "0008_add_workspace_isolation_to_documents_and_chunks")

    conn = engine.connect()
    outer_trans = conn.begin()
    session = Session(bind=conn, join_transaction_mode="create_savepoint")

    settings = Settings(
        DATABASE_URL=test_url,
        DOCUMENT_STORAGE_PATH=str(tmp_path / "recovery_storage"),
        _env_file=None,
    )
    storage = LocalStorageService(root_dir=tmp_path / "recovery_storage", max_size_mb=25)
    emb_provider = DeterministicMockEmbeddingProvider()
    emb_service = EmbeddingService(db=session, provider=emb_provider, settings=settings)

    ingestion_service = IngestionService(
        db=session,
        storage=storage,
        embedding_service=emb_service,
        settings=settings,
    )

    try:
        yield session, ingestion_service, storage, settings
    finally:
        session.close()
        outer_trans.rollback()
        conn.close()


class TestIngestionJobStateControls:
    """Verify atomic claims, lease expiration, stale job recovery, and idempotent retries."""

    def _create_test_doc(
        self,
        session: Session,
        storage: LocalStorageService,
        status: DocumentStatus = DocumentStatus.UPLOADED,
        content: bytes = b"# Test Document\n\nContent for job state verification.",
    ) -> Document:
        doc_id = uuid.uuid4()
        storage_key = storage.save(content, content_type="text/markdown", original_filename="test.md")

        doc = Document(
            id=doc_id,
            original_filename="test.md",
            content_type="text/markdown",
            size_bytes=len(content),
            sha256="test_hash_" + doc_id.hex[:16],
            storage_key=storage_key,
            status=status,
        )
        session.add(doc)
        session.commit()
        session.refresh(doc)
        return doc

    def test_atomic_claim_and_concurrency_rejection(
        self,
        isolated_pg_session: tuple[Session, IngestionService, LocalStorageService, Settings],
    ) -> None:
        """First worker successfully claims document; concurrent second worker is rejected."""
        session, ingestion_service, storage, _ = isolated_pg_session
        doc = self._create_test_doc(session, storage, status=DocumentStatus.UPLOADED)

        # Worker 1 claims document
        claimed_doc = ingestion_service.claim_document_for_processing(doc.id, lease_timeout_seconds=300.0)
        assert claimed_doc.status == DocumentStatus.PROCESSING

        # Worker 2 attempts concurrent claim while lease is active
        with pytest.raises(DocumentBusyError, match="currently being processed"):
            ingestion_service.claim_document_for_processing(doc.id, lease_timeout_seconds=300.0)

    def test_lease_expiry_allows_stale_job_recovery(
        self,
        isolated_pg_session: tuple[Session, IngestionService, LocalStorageService, Settings],
    ) -> None:
        """Document left in PROCESSING whose lease expired is reclaimed by the next worker."""
        session, ingestion_service, storage, _ = isolated_pg_session
        doc = self._create_test_doc(session, storage, status=DocumentStatus.PROCESSING)

        # Artificially age the updated_at timestamp beyond lease timeout
        stale_time = datetime.now(timezone.utc) - timedelta(seconds=1200)
        session.execute(
            sa.update(Document).where(Document.id == doc.id).values(updated_at=stale_time)
        )
        session.commit()
        session.refresh(doc)

        # Worker claims stale job with lease_timeout_seconds=600
        claimed_doc = ingestion_service.claim_document_for_processing(doc.id, lease_timeout_seconds=600.0)
        assert claimed_doc.status == DocumentStatus.PROCESSING
        session.refresh(doc)
        # updated_at has been renewed to now
        assert doc.updated_at > stale_time

    def test_active_job_protected_from_theft(
        self,
        isolated_pg_session: tuple[Session, IngestionService, LocalStorageService, Settings],
    ) -> None:
        """An active job whose lease has not expired cannot be claimed or stolen."""
        session, ingestion_service, storage, _ = isolated_pg_session
        doc = self._create_test_doc(session, storage, status=DocumentStatus.PROCESSING)

        # updated_at is within lease
        recent_time = datetime.now(timezone.utc) - timedelta(seconds=60)
        session.execute(
            sa.update(Document).where(Document.id == doc.id).values(updated_at=recent_time)
        )
        session.commit()

        # Attempt to claim raises DocumentBusyError
        with pytest.raises(DocumentBusyError, match="lease active"):
            ingestion_service.claim_document_for_processing(doc.id, lease_timeout_seconds=600.0)

    def test_recover_stale_jobs_selective(
        self,
        isolated_pg_session: tuple[Session, IngestionService, LocalStorageService, Settings],
    ) -> None:
        """recover_stale_jobs only transitions expired processing jobs without touching active jobs."""
        session, ingestion_service, storage, _ = isolated_pg_session

        # Doc 1: Stale processing job
        doc_stale = self._create_test_doc(session, storage, status=DocumentStatus.PROCESSING)
        stale_time = datetime.now(timezone.utc) - timedelta(seconds=2000)
        session.execute(sa.update(Document).where(Document.id == doc_stale.id).values(updated_at=stale_time))

        # Doc 2: Active processing job
        doc_active = self._create_test_doc(session, storage, status=DocumentStatus.PROCESSING)
        active_time = datetime.now(timezone.utc) - timedelta(seconds=30)
        session.execute(sa.update(Document).where(Document.id == doc_active.id).values(updated_at=active_time))

        # Doc 3: Uploaded job
        doc_uploaded = self._create_test_doc(session, storage, status=DocumentStatus.UPLOADED)
        session.commit()

        # Run recovery with 600s lease timeout
        recovered = ingestion_service.recover_stale_jobs(
            lease_timeout_seconds=600.0,
            target_status=DocumentStatus.FAILED,
        )

        assert doc_stale.id in recovered
        assert doc_active.id not in recovered
        assert doc_uploaded.id not in recovered

        session.refresh(doc_stale)
        session.refresh(doc_active)
        session.refresh(doc_uploaded)

        assert doc_stale.status == DocumentStatus.FAILED
        assert doc_active.status == DocumentStatus.PROCESSING
        assert doc_uploaded.status == DocumentStatus.UPLOADED

    def test_idempotent_retry_on_failed_document(
        self,
        isolated_pg_session: tuple[Session, IngestionService, LocalStorageService, Settings],
    ) -> None:
        """A document in FAILED status can be retried and completes to READY."""
        session, ingestion_service, storage, _ = isolated_pg_session
        doc = self._create_test_doc(session, storage, status=DocumentStatus.FAILED)

        # Retry ingestion
        result = ingestion_service.ingest_document(doc.id)
        assert result.status == DocumentStatus.READY
        assert result.chunk_count >= 1

        session.refresh(doc)
        assert doc.status == DocumentStatus.READY

    def test_duplicate_chunk_prevention_on_retry(
        self,
        isolated_pg_session: tuple[Session, IngestionService, LocalStorageService, Settings],
    ) -> None:
        """Retrying or re-ingesting a document atomically replaces chunks without duplicate records."""
        session, ingestion_service, storage, _ = isolated_pg_session
        doc = self._create_test_doc(session, storage, status=DocumentStatus.UPLOADED)

        # Run initial ingestion
        res1 = ingestion_service.ingest_document(doc.id)
        assert res1.status == DocumentStatus.READY
        initial_chunks = session.query(Chunk).filter(Chunk.document_id == doc.id).count()
        initial_embs = session.query(ChunkEmbedding).filter(ChunkEmbedding.document_id == doc.id).count()
        assert initial_chunks >= 1
        assert initial_embs == initial_chunks

        # Re-run ingestion with different content
        content_v2 = b"# Updated Document\n\nBrand new single paragraph."
        res2 = ingestion_service.ingest_document(doc.id, content=content_v2)
        assert res2.status == DocumentStatus.READY

        final_chunks = session.query(Chunk).filter(Chunk.document_id == doc.id).count()
        final_embs = session.query(ChunkEmbedding).filter(ChunkEmbedding.document_id == doc.id).count()

        # Atomic replacement ensures no duplicate chunk accumulation
        assert final_chunks == len(res2.chunks)
        assert final_embs == len(res2.chunks)
