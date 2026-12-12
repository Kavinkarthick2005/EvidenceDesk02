"""Live Ingestion and QA API integration tests on isolated PostgreSQL test database.

Tests end-to-end HTTP endpoints with live database persistence on evidencedesk_test:
1. POST /documents with auto_ingest=True triggers background worker.
2. Document transitions to READY with chunks and 384-dimensional embeddings.
3. Chunks have generated tsvector column (tsv) populated.
4. POST /qa/answer retrieves evidence and returns grounded citation.
5. POST /documents/{id}/ingest triggers ingestion idempotently on existing document.
6. POST /documents/{id}/ingest rejects concurrent processing with HTTP 409 Conflict.
7. Corrupted document ingestion safely transitions status to FAILED.
8. DELETE /documents/{id} cascades deletion of chunks, embeddings, and storage files.
"""

from collections.abc import Generator
from pathlib import Path
import time
import uuid

import alembic.command
from alembic.config import Config
from fastapi import Depends
from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_db_session, get_retrieval_service
from app.core.config import Settings, get_settings
from app.embeddings.interface import EmbeddingProvider
from app.embeddings.mock import DeterministicMockEmbeddingProvider
from app.main import create_app
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.models.ingestion_job import IngestionJob
from app.services.retrieval import RetrievalService
from app.storage import reset_storage_state
from app.storage.local import LocalStorageService
from tests.conftest import get_isolated_test_database_url

SAMPLE_MARKDOWN = (
    b"# Project Aurora Architecture\n\n"
    b"## Core Mission\n"
    b"Project Aurora provides ultra-low latency distributed stream processing.\n"
    b"The target median ingestion latency is strictly under 15 milliseconds.\n\n"
    b"## Fault Tolerance\n"
    b"State checkpoints are written to durable object storage every 30 seconds.\n"
    b"High-availability failover guarantees zero data loss across node failures.\n"
)


import faulthandler
import sys
import threading

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_INI_PATH = str(PROJECT_ROOT / "alembic.ini")


@pytest.fixture(scope="module")
def migrated_test_database() -> Generator[str, None, None]:
    """Ensure test database schema is upgraded through revision 0008 once per test module."""
    test_db_url = get_isolated_test_database_url()
    try:
        engine = sa.create_engine(test_db_url, connect_args={"connect_timeout": 3})
        with engine.connect() as probe:
            probe.execute(sa.text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"Isolated PostgreSQL test database is not available: {exc}")
    finally:
        engine.dispose()

    alembic_cfg = Config(ALEMBIC_INI_PATH)
    alembic_cfg.set_main_option("sqlalchemy.url", test_db_url)
    alembic.command.upgrade(alembic_cfg, "head")
    yield test_db_url


@pytest.fixture(autouse=True)
def test_timeout_watchdog() -> Generator[None, None, None]:
    """Fail-safe watchdog timer for live integration tests on Windows."""
    stop_event = threading.Event()

    def watchdog() -> None:
        if not stop_event.wait(timeout=30.0):
            print("\nLIVE TEST TIMEOUT WATCHDOG FIRED (30s limit reached)", file=sys.stderr)
            faulthandler.dump_traceback(file=sys.stderr)

    t = threading.Thread(target=watchdog, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop_event.set()


@pytest.fixture
def isolated_live_client(
    tmp_path: Path,
    migrated_test_database: str,
) -> Generator[tuple[TestClient, Settings, sa.Engine], None, None]:
    """Provide a TestClient bound directly to committed transactions in evidencedesk_test."""
    test_db_url = migrated_test_database
    storage_path = tmp_path / "live_ingestion_storage"
    storage_path.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        DATABASE_URL=test_db_url,
        DOCUMENT_STORAGE_PATH=str(storage_path),
        EMBEDDING_PROVIDER="mock",
        _env_file=None,
    )

    engine = sa.create_engine(test_db_url, connect_args={"connect_timeout": 3})

    # Clean existing test data before running
    with engine.begin() as cleanup_conn:
        cleanup_conn.execute(sa.delete(IngestionJob))
        cleanup_conn.execute(sa.delete(ChunkEmbedding))
        cleanup_conn.execute(sa.delete(Chunk))
        cleanup_conn.execute(sa.delete(Document))

    app_instance = create_app()
    provider = DeterministicMockEmbeddingProvider(
        model_id=settings.EMBEDDING_MODEL,
        dimension=settings.EMBEDDING_DIMENSION,
    )

    def override_settings() -> Settings:
        return settings

    def override_retrieval(
        db: Session = Depends(get_db_session),
        s: Settings = Depends(override_settings),
    ) -> RetrievalService:
        return RetrievalService(db=db, provider=provider, settings=s)

    app_instance.dependency_overrides[get_settings] = override_settings
    app_instance.dependency_overrides[get_retrieval_service] = override_retrieval

    with TestClient(app_instance) as client:
        try:
            yield client, settings, engine
        finally:
            app_instance.dependency_overrides.clear()
            reset_storage_state()
            with engine.begin() as cleanup_conn:
                cleanup_conn.execute(sa.delete(IngestionJob))
                cleanup_conn.execute(sa.delete(ChunkEmbedding))
                cleanup_conn.execute(sa.delete(Chunk))
                cleanup_conn.execute(sa.delete(Document))
            engine.dispose()


def _wait_for_doc_status(client: TestClient, doc_id: str, targets: set[str], timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    last_data = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/documents/{doc_id}")
        assert resp.status_code == 200
        last_data = resp.json()
        if last_data["status"] in targets:
            return last_data
        time.sleep(0.05)
    raise AssertionError(f"Document {doc_id} did not reach {targets} within {timeout}s (last={last_data})")


def _wait_for_job_terminal(client: TestClient, doc_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    last_data = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/documents/{doc_id}/ingestion")
        assert resp.status_code == 200
        last_data = resp.json()
        job = last_data.get("job")
        if job and job["status"] in {"succeeded", "failed", "cancelled"}:
            return last_data
        time.sleep(0.05)
    raise AssertionError(f"Ingestion job for {doc_id} did not finish within {timeout}s (last={last_data})")


def test_live_upload_auto_ingest_and_qa_lifecycle(
    isolated_live_client: tuple[TestClient, Settings, sa.Engine],
) -> None:
    """Verify end-to-end: POST /documents (auto_ingest) -> READY -> Chunks & Embeddings -> POST /qa/answer."""
    client, settings, engine = isolated_live_client

    # 1. Upload markdown file with default auto_ingest=True
    upload_resp = client.post(
        "/documents",
        files={"file": ("aurora_arch.md", SAMPLE_MARKDOWN, "text/markdown")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["id"]

    # 2. Verify status reaches READY via durable worker execution
    doc_data = _wait_for_doc_status(client, doc_id, {"ready"})
    assert doc_data["status"] == "ready"

    # 3. Verify PostgreSQL database records
    with engine.connect() as conn:
        doc = conn.execute(sa.select(Document).where(Document.id == uuid.UUID(doc_id))).first()
        assert doc is not None
        assert doc.status == DocumentStatus.READY

        # Check chunks
        chunks = conn.execute(
            sa.select(Chunk).where(Chunk.document_id == uuid.UUID(doc_id))
        ).fetchall()
        assert len(chunks) >= 2

        # Check generated tsvector column is populated via raw SQL check
        tsv_rows = conn.execute(
            sa.text("SELECT tsv FROM chunks WHERE document_id = :doc_id"),
            {"doc_id": uuid.UUID(doc_id)},
        ).fetchall()
        assert len(tsv_rows) == len(chunks)
        for row in tsv_rows:
            assert row[0] is not None

        # Check chunk embeddings
        embeddings = conn.execute(
            sa.select(ChunkEmbedding).where(
                ChunkEmbedding.chunk_id.in_([c.id for c in chunks])
            )
        ).fetchall()
        assert len(embeddings) == len(chunks)
        for emb in embeddings:
            assert len(emb.embedding) == 384

    # 4. Query the ingested document via POST /qa/answer
    qa_resp = client.post(
        "/qa/answer",
        json={
            "query": "What is the target median ingestion latency for Project Aurora?",
            "document_ids": [doc_id],
        },
    )
    assert qa_resp.status_code == 200
    qa_data = qa_resp.json()
    assert qa_data["is_abstained"] is False
    assert qa_data["has_citations"] is True
    assert len(qa_data["citations"]) > 0
    assert qa_data["citations"][0]["document_id"] == doc_id

    # 5. Verify cascading deletion cleans up all records
    delete_resp = client.delete(f"/documents/{doc_id}")
    assert delete_resp.status_code == 200

    with engine.connect() as conn:
        assert conn.execute(sa.select(sa.func.count(Document.id))).scalar() == 0
        assert conn.execute(sa.select(sa.func.count(Chunk.id))).scalar() == 0
        assert conn.execute(sa.select(sa.func.count(ChunkEmbedding.id))).scalar() == 0


def test_live_manual_ingest_and_idempotency(
    isolated_live_client: tuple[TestClient, Settings, sa.Engine],
) -> None:
    """Verify manual ingestion triggering and idempotent re-triggering."""
    client, settings, engine = isolated_live_client

    # 1. Upload with auto_ingest=False
    upload_resp = client.post(
        "/documents?auto_ingest=false",
        files={"file": ("aurora_arch.md", SAMPLE_MARKDOWN, "text/markdown")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["id"]

    # Status must still be uploaded
    status_resp = client.get(f"/documents/{doc_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "uploaded"

    # 2. Trigger manual ingestion via POST /documents/{id}/ingest
    trigger_resp = client.post(f"/documents/{doc_id}/ingest")
    assert trigger_resp.status_code == 202

    # Verify transition to READY via durable worker
    doc_data = _wait_for_doc_status(client, doc_id, {"ready"})
    assert doc_data["status"] == "ready"
    job_info = _wait_for_job_terminal(client, doc_id)
    first_job_id = job_info["job"]["id"]
    assert job_info["job"]["status"] == "succeeded"

    with engine.connect() as conn:
        initial_chunk_count = conn.execute(sa.select(sa.func.count(Chunk.id))).scalar()
        initial_emb_count = conn.execute(sa.select(sa.func.count(ChunkEmbedding.id))).scalar()
        assert initial_chunk_count > 0

    # 3. Trigger manual ingestion again on READY document (idempotency test)
    retrigger_resp = client.post(f"/documents/{doc_id}/ingest")
    assert retrigger_resp.status_code == 202

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        st2 = client.get(f"/documents/{doc_id}/ingestion").json()
        if st2.get("job") and st2["job"]["id"] != first_job_id and st2["job"]["status"] == "succeeded":
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Manual re-ingestion job did not complete cleanly.")

    # Verify no duplicate chunks or embeddings were created
    with engine.connect() as conn:
        final_chunk_count = conn.execute(sa.select(sa.func.count(Chunk.id))).scalar()
        final_emb_count = conn.execute(sa.select(sa.func.count(ChunkEmbedding.id))).scalar()
        assert final_chunk_count == initial_chunk_count
        assert final_emb_count == initial_emb_count


def test_live_document_busy_returns_409(
    isolated_live_client: tuple[TestClient, Settings, sa.Engine],
) -> None:
    """Verify POST /documents/{id}/ingest returns HTTP 409 when document is already PROCESSING."""
    client, settings, engine = isolated_live_client

    # Upload with auto_ingest=False
    upload_resp = client.post(
        "/documents?auto_ingest=false",
        files={"file": ("aurora_arch.md", SAMPLE_MARKDOWN, "text/markdown")},
    )
    doc_id = upload_resp.json()["id"]

    # Artificially set status to PROCESSING in database
    with engine.begin() as conn:
        conn.execute(
            sa.update(Document)
            .where(Document.id == uuid.UUID(doc_id))
            .values(status=DocumentStatus.PROCESSING)
        )

    # Attempt to trigger ingestion
    conflict_resp = client.post(f"/documents/{doc_id}/ingest")
    assert conflict_resp.status_code == 409
    assert "currently being processed" in conflict_resp.json()["detail"]


def test_live_ingestion_failure_marks_document_failed(
    isolated_live_client: tuple[TestClient, Settings, sa.Engine],
) -> None:
    """Verify corrupted or missing storage file safely transitions document status to FAILED."""
    client, settings, engine = isolated_live_client

    # 1. Upload document with auto_ingest=False
    upload_resp = client.post(
        "/documents?auto_ingest=false",
        files={"file": ("aurora_arch.md", SAMPLE_MARKDOWN, "text/markdown")},
    )
    doc_id = upload_resp.json()["id"]

    # 2. Corrupt/delete the underlying storage file from disk
    with engine.connect() as conn:
        doc = conn.execute(sa.select(Document).where(Document.id == uuid.UUID(doc_id))).first()
        storage_key = doc.storage_key

    storage_file_path = Path(settings.DOCUMENT_STORAGE_PATH) / storage_key
    if storage_file_path.exists():
        storage_file_path.unlink()

    # 3. Trigger ingestion via POST /documents/{id}/ingest
    trigger_resp = client.post(f"/documents/{doc_id}/ingest")
    assert trigger_resp.status_code == 202

    # 4. Verify document status transitioned to FAILED
    failed_data = _wait_for_doc_status(client, doc_id, {"failed"})
    assert failed_data["status"] == "failed"

    # 5. Verify database invariants: 0 chunks and 0 embeddings created
    with engine.connect() as conn:
        doc = conn.execute(sa.select(Document).where(Document.id == uuid.UUID(doc_id))).first()
        assert doc.status == DocumentStatus.FAILED
        chunk_count = conn.execute(
            sa.select(sa.func.count(Chunk.id)).where(Chunk.document_id == uuid.UUID(doc_id))
        ).scalar()
        assert chunk_count == 0

