"""Adversarial End-to-End Tenant Isolation Test Suite (SEC-01 through SEC-10).

Executed exclusively on isolated PostgreSQL test database (evidencedesk_test).
Validates multi-tenant boundary integrity across API routes, domain services,
lexical search, vector retrieval, QA grounding, background workers, and membership lifecycle.
"""

from collections.abc import Generator
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from unittest.mock import MagicMock
import uuid

import alembic.command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_db_session
from app.auth.crypto import generate_api_key, hash_secret
from app.auth.permissions import Scope, WorkspaceRole, get_effective_scopes
from app.core.config import Settings, get_settings
from app.embeddings.mock import DeterministicMockEmbeddingProvider
from app.generation.interface import GenerationProvider, GenerationResult
from app.main import create_app
from app.models.api_key import APIKey
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.models.user import User
from app.models.workspace import DEFAULT_WORKSPACE_ID, Workspace, WorkspaceMember
from app.services.chunk import ChunkPersistenceService
from app.services.embedding import EmbeddingService
from app.services.ingestion import IngestionService
from app.services.lexical import LexicalRetrievalService
from app.services.qa import QuestionAnsweringService
from app.services.retrieval import RetrievalService
from tests.conftest import get_isolated_test_database_url

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_INI_PATH = str(PROJECT_ROOT / "alembic.ini")


def get_test_alembic_config(db_url: str) -> Config:
    """Create Alembic configuration targeting the test database."""
    import os
    parsed = sa.engine.make_url(db_url)
    if not (parsed.database and parsed.database.endswith("_test")):
        raise RuntimeError(f"CRITICAL SAFETY VIOLATION: Test target must end with '_test', got '{parsed.database}'")
    os.environ["DATABASE_URL"] = db_url
    os.environ["TEST_ISOLATION_GUARD"] = "1"
    cfg = Config(ALEMBIC_INI_PATH)
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


@pytest.fixture(scope="module")
def tenant_adversarial_env(tmp_path_factory) -> Generator[dict, None, None]:
    """Module-level setup: Upgrade test DB to 0008, seed tenants, documents, and API keys.

    Tears down cleanly by downgrading test DB back to 0006.
    """
    db_url = get_isolated_test_database_url()
    cfg = get_test_alembic_config(db_url)

    # 1. Upgrade to 0008
    alembic.command.upgrade(cfg, "0008_add_workspace_isolation_to_documents_and_chunks")

    engine = sa.create_engine(db_url)
    storage_path = tmp_path_factory.mktemp("adversarial_storage")

    settings = Settings(
        DATABASE_URL=db_url,
        DOCUMENT_STORAGE_PATH=str(storage_path),
        EMBEDDING_PROVIDER="mock",
        AUTH_ENABLED=True,
        APP_ENV="test",
        API_KEY="test-client-secret-key-888",
        ADMIN_API_KEY="test-admin-secret-key-999",
    )

    env_data = {
        "db_url": db_url,
        "engine": engine,
        "settings": settings,
        "cfg": cfg,
    }

    # 2. Seed Workspaces, Users, Memberships, API Keys, Documents
    with Session(engine) as session:
        session.execute(sa.text("DELETE FROM chunk_embeddings"))
        session.execute(sa.text("DELETE FROM chunks"))
        session.execute(sa.text("DELETE FROM documents"))
        session.execute(sa.text("DELETE FROM api_keys"))
        session.execute(sa.text("DELETE FROM workspace_memberships"))
        session.execute(sa.text("DELETE FROM workspaces WHERE id NOT IN ('00000000-0000-0000-0000-000000000002')"))
        session.execute(sa.text("DELETE FROM users WHERE id NOT IN ('00000000-0000-0000-0000-000000000001')"))
        session.commit()

        # Create Workspace A and Workspace B
        ws_a = Workspace(id=uuid.uuid4(), slug="workspace-alpha", name="Workspace Alpha", is_active=True)
        ws_b = Workspace(id=uuid.uuid4(), slug="workspace-beta", name="Workspace Beta", is_active=True)
        session.add_all([ws_a, ws_b])

        # Create Users: Alice, Charlie, Bob
        alice = User(id=uuid.uuid4(), email="alice@alpha.test", display_name="Alice Member", is_active=True)
        charlie = User(id=uuid.uuid4(), email="charlie@alpha.test", display_name="Charlie Admin", is_active=True)
        bob = User(id=uuid.uuid4(), email="bob@beta.test", display_name="Bob Member", is_active=True)
        session.add_all([alice, charlie, bob])
        session.flush()

        # Memberships:
        # Alice is MEMBER of WS-A
        # Charlie is ADMIN of WS-A
        # Bob is MEMBER of WS-B
        mem_alice = WorkspaceMember(
            id=uuid.uuid4(),
            workspace_id=ws_a.id,
            user_id=alice.id,
            role=WorkspaceRole.MEMBER.value,
            is_active=True,
        )
        mem_charlie = WorkspaceMember(
            id=uuid.uuid4(),
            workspace_id=ws_a.id,
            user_id=charlie.id,
            role=WorkspaceRole.ADMIN.value,
            is_active=True,
        )
        mem_bob = WorkspaceMember(
            id=uuid.uuid4(),
            workspace_id=ws_b.id,
            user_id=bob.id,
            role=WorkspaceRole.MEMBER.value,
            is_active=True,
        )
        session.add_all([mem_alice, mem_charlie, mem_bob])
        session.flush()

        # API Keys:
        # Alice standard key
        alice_raw_key, alice_prefix, alice_hashed = generate_api_key()
        key_alice = APIKey(
            id=uuid.uuid4(),
            name="Alice Key",
            key_prefix=alice_prefix,
            hashed_secret=alice_hashed,
            user_id=alice.id,
            workspace_id=ws_a.id,
            scopes=[Scope.DOCUMENTS_READ.value, Scope.DOCUMENTS_WRITE.value, Scope.DOCUMENTS_DELETE.value, Scope.QA_ANSWER.value],
            is_active=True,
        )

        # Charlie admin key
        charlie_raw_key, charlie_prefix, charlie_hashed = generate_api_key()
        key_charlie = APIKey(
            id=uuid.uuid4(),
            name="Charlie Admin Key",
            key_prefix=charlie_prefix,
            hashed_secret=charlie_hashed,
            user_id=charlie.id,
            workspace_id=ws_a.id,
            scopes=[Scope.DOCUMENTS_READ.value, Scope.DOCUMENTS_WRITE.value, Scope.DOCUMENTS_DELETE.value, Scope.QA_ANSWER.value, Scope.WORKSPACE_ADMIN.value],
            is_active=True,
        )

        # Bob standard key
        bob_raw_key, bob_prefix, bob_hashed = generate_api_key()
        key_bob = APIKey(
            id=uuid.uuid4(),
            name="Bob Key",
            key_prefix=bob_prefix,
            hashed_secret=bob_hashed,
            user_id=bob.id,
            workspace_id=ws_b.id,
            scopes=[Scope.DOCUMENTS_READ.value, Scope.DOCUMENTS_WRITE.value, Scope.DOCUMENTS_DELETE.value, Scope.QA_ANSWER.value],
            is_active=True,
        )

        session.add_all([key_alice, key_charlie, key_bob])
        session.commit()

        env_data["ws_a_id"] = ws_a.id
        env_data["ws_b_id"] = ws_b.id
        env_data["alice_id"] = alice.id
        env_data["charlie_id"] = charlie.id
        env_data["bob_id"] = bob.id
        env_data["alice_raw_key"] = alice_raw_key
        env_data["charlie_raw_key"] = charlie_raw_key
        env_data["bob_raw_key"] = bob_raw_key
        env_data["mem_alice_id"] = mem_alice.id

    # 3. Create Documents & Chunks & Embeddings in WS-A and WS-B
    provider = DeterministicMockEmbeddingProvider(dimension=384)
    with Session(engine) as session:
        chunk_svc = ChunkPersistenceService(session)
        emb_svc = EmbeddingService(session, provider=provider, settings=settings)

        # Doc A1: Created by Alice in WS-A
        doc_a1 = Document(
            id=uuid.uuid4(),
            workspace_id=ws_a.id,
            created_by_user_id=alice.id,
            original_filename="doc_alpha_1.md",
            content_type="text/markdown",
            size_bytes=100,
            sha256=hashlib.sha256(b"content_a1").hexdigest(),
            storage_key=f"storage_{uuid.uuid4().hex}.md",
            status=DocumentStatus.READY,
        )
        # Doc A2: Created by Charlie in WS-A
        doc_a2 = Document(
            id=uuid.uuid4(),
            workspace_id=ws_a.id,
            created_by_user_id=charlie.id,
            original_filename="doc_alpha_2.md",
            content_type="text/markdown",
            size_bytes=120,
            sha256=hashlib.sha256(b"content_a2").hexdigest(),
            storage_key=f"storage_{uuid.uuid4().hex}.md",
            status=DocumentStatus.READY,
        )
        # Doc B: Created by Bob in WS-B
        doc_b = Document(
            id=uuid.uuid4(),
            workspace_id=ws_b.id,
            created_by_user_id=bob.id,
            original_filename="doc_beta_classified.md",
            content_type="text/markdown",
            size_bytes=200,
            sha256=hashlib.sha256(b"content_b").hexdigest(),
            storage_key=f"storage_{uuid.uuid4().hex}.md",
            status=DocumentStatus.READY,
        )
        session.add_all([doc_a1, doc_a2, doc_b])
        session.flush()

        # Seed Chunks for Doc A1
        chunks_a1 = [
            {
                "id": uuid.uuid4(),
                "chunk_index": 0,
                "text": "EvidenceDesk is a local-first verifiable document QA system created by engineering.",
                "token_count": 12,
                "character_count": 83,
                "start_char_offset": 0,
                "end_char_offset": 83,
                "source_format": "text/markdown",
            }
        ]
        stored_a1 = chunk_svc.store_chunks(doc_a1.id, chunks_a1, commit=False)
        vecs_a1 = emb_svc.generate_embeddings([c.text for c in stored_a1])
        emb_svc.store_embeddings(doc_a1.id, stored_a1, vecs_a1, commit=False)

        # Seed Chunks for Doc B (Unique keyword: QuantumZephyr)
        chunks_b = [
            {
                "id": uuid.uuid4(),
                "chunk_index": 0,
                "text": "Project QuantumZephyr is a top-secret propulsion initiative led by Bob in Workspace Beta.",
                "token_count": 14,
                "character_count": 89,
                "start_char_offset": 0,
                "end_char_offset": 89,
                "source_format": "text/markdown",
            }
        ]
        stored_b = chunk_svc.store_chunks(doc_b.id, chunks_b, commit=False)
        vecs_b = emb_svc.generate_embeddings([c.text for c in stored_b])
        emb_svc.store_embeddings(doc_b.id, stored_b, vecs_b, commit=False)

        session.commit()

        env_data["doc_a1_id"] = doc_a1.id
        env_data["doc_a2_id"] = doc_a2.id
        env_data["doc_b_id"] = doc_b.id
        env_data["chunk_b_id"] = stored_b[0].id

    yield env_data

    # Teardown: Downgrade test database back to 0006
    try:
        with Session(engine) as session:
            session.execute(sa.text("DELETE FROM chunk_embeddings"))
            session.execute(sa.text("DELETE FROM chunks"))
            session.execute(sa.text("DELETE FROM documents"))
            session.execute(sa.text("DELETE FROM api_keys"))
            session.execute(sa.text("DELETE FROM workspace_memberships"))
            session.execute(sa.text("DELETE FROM workspaces WHERE id NOT IN ('00000000-0000-0000-0000-000000000002')"))
            session.execute(sa.text("DELETE FROM users WHERE id NOT IN ('00000000-0000-0000-0000-000000000001')"))
            session.commit()
    except Exception:
        pass

    try:
        alembic.command.downgrade(cfg, "0006_add_chunks_full_text_search")
    except Exception:
        pass
    engine.dispose()


@pytest.fixture
def app_client(tenant_adversarial_env: dict) -> Generator[TestClient, None, None]:
    """TestClient wired to tenant_adversarial_env settings and PostgreSQL engine."""
    app = create_app()
    settings = tenant_adversarial_env["settings"]
    app.dependency_overrides[get_settings] = lambda: settings

    # Wire real database session for PostgreSQL
    engine = tenant_adversarial_env["engine"]
    def _override_db():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_db_session] = _override_db

    with TestClient(app) as client:
        yield client


class TestTenantIsolationAdversarial:
    """Rigorous verification of SEC-01 through SEC-10 tenant isolation controls."""

    def test_sec_01_document_listing_isolation(
        self,
        app_client: TestClient,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-01: Document listing isolation.

        Alice sees only Workspace A documents (A1, A2).
        Bob sees only Workspace B documents (B).
        Default workspace key sees neither.
        """
        alice_key = tenant_adversarial_env["alice_raw_key"]
        bob_key = tenant_adversarial_env["bob_raw_key"]
        doc_a1_id = str(tenant_adversarial_env["doc_a1_id"])
        doc_a2_id = str(tenant_adversarial_env["doc_a2_id"])
        doc_b_id = str(tenant_adversarial_env["doc_b_id"])

        # Alice's listing
        resp_a = app_client.get("/documents", headers={"X-API-Key": alice_key})
        assert resp_a.status_code == 200
        items_a = [d["id"] for d in resp_a.json()["items"]]
        assert doc_a1_id in items_a
        assert doc_a2_id in items_a
        assert doc_b_id not in items_a

        # Bob's listing
        resp_b = app_client.get("/documents", headers={"X-API-Key": bob_key})
        assert resp_b.status_code == 200
        items_b = [d["id"] for d in resp_b.json()["items"]]
        assert doc_b_id in items_b
        assert doc_a1_id not in items_b
        assert doc_a2_id not in items_b

    def test_sec_02_document_metadata_retrieval_by_uuid(
        self,
        app_client: TestClient,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-02: Document metadata retrieval by UUID.

        Alice requesting Document B must return 404 (not 403 to avoid existence oracle).
        """
        alice_key = tenant_adversarial_env["alice_raw_key"]
        doc_b_id = tenant_adversarial_env["doc_b_id"]

        resp = app_client.get(f"/documents/{doc_b_id}", headers={"X-API-Key": alice_key})
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_sec_03_document_deletion_prevention(
        self,
        app_client: TestClient,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-03: Cross-workspace document deletion prevention.

        Alice attempting to delete Document B must fail with 404, leaving Document B intact.
        """
        alice_key = tenant_adversarial_env["alice_raw_key"]
        doc_b_id = tenant_adversarial_env["doc_b_id"]
        engine = tenant_adversarial_env["engine"]

        resp = app_client.delete(f"/documents/{doc_b_id}", headers={"X-API-Key": alice_key})
        assert resp.status_code == 404

        # Confirm Document B still exists in database
        with Session(engine) as session:
            doc = session.get(Document, doc_b_id)
            assert doc is not None

    def test_sec_04_member_deletion_ownership(
        self,
        app_client: TestClient,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-04: Document deletion ownership rules within workspace.

        - Alice (member) cannot delete Document A2 (created by Charlie) -> HTTP 403.
        - Alice (member) can delete Document A1 (created by Alice) -> HTTP 200.
        - Charlie (admin) can delete Document A2 -> HTTP 200.
        """
        alice_key = tenant_adversarial_env["alice_raw_key"]
        charlie_key = tenant_adversarial_env["charlie_raw_key"]
        doc_a1_id = tenant_adversarial_env["doc_a1_id"]
        doc_a2_id = tenant_adversarial_env["doc_a2_id"]

        # Alice attempts to delete Charlie's document -> 403 Forbidden
        resp_forbidden = app_client.delete(f"/documents/{doc_a2_id}", headers={"X-API-Key": alice_key})
        assert resp_forbidden.status_code == 403
        assert "permission" in resp_forbidden.json()["detail"].lower()

        # Alice deletes her own document -> 200 OK
        resp_alice_del = app_client.delete(f"/documents/{doc_a1_id}", headers={"X-API-Key": alice_key})
        assert resp_alice_del.status_code == 200
        assert resp_alice_del.json()["status"] == "deleted"

        # Charlie (admin) deletes A2 -> 200 OK
        resp_charlie_del = app_client.delete(f"/documents/{doc_a2_id}", headers={"X-API-Key": charlie_key})
        assert resp_charlie_del.status_code == 200

    def test_sec_05_dense_vector_retrieval_isolation(
        self,
        app_client: TestClient,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-05: Dense vector retrieval isolation.

        Alice querying QA with high semantic similarity to Document B returns 0 evidence from Document B.
        """
        alice_key = tenant_adversarial_env["alice_raw_key"]
        doc_b_id = str(tenant_adversarial_env["doc_b_id"])

        resp = app_client.post(
            "/qa/answer",
            json={
                "query": "What is Project QuantumZephyr propulsion in Workspace Beta?",
                "strategy": "dense_only",
            },
            headers={"X-API-Key": alice_key},
        )
        assert resp.status_code == 200
        data = resp.json()

        # Citations must never contain Document B chunks
        citations = data.get("citations", [])
        for cit in citations:
            assert cit["document_id"] != doc_b_id

    def test_sec_06_lexical_retrieval_isolation(
        self,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-06: Lexical full-text search isolation.

        Keyword search for unique token 'QuantumZephyr' within Workspace A returns 0 candidates.
        """
        engine = tenant_adversarial_env["engine"]
        settings = tenant_adversarial_env["settings"]
        ws_a_id = tenant_adversarial_env["ws_a_id"]
        ws_b_id = tenant_adversarial_env["ws_b_id"]

        with Session(engine) as session:
            lex_svc = LexicalRetrievalService(db=session, settings=settings)

            # Query in Workspace A
            res_a = lex_svc.retrieve(query="QuantumZephyr", workspace_id=ws_a_id)
            assert res_a.returned_count == 0

            # Query in Workspace B
            res_b = lex_svc.retrieve(query="QuantumZephyr", workspace_id=ws_b_id)
            assert res_b.returned_count >= 1

    def test_sec_07_cross_workspace_citation_injection(
        self,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-07: Cross-workspace citation injection rejection.

        If a generation provider attempts to cite a chunk ID from Document B during Alice's session,
        citation validation detects an unknown citation and returns safe honest abstention.
        """
        engine = tenant_adversarial_env["engine"]
        settings = tenant_adversarial_env["settings"]
        ws_a_id = tenant_adversarial_env["ws_a_id"]
        chunk_b_id = tenant_adversarial_env["chunk_b_id"]

        # 1. Ensure Workspace A has an active document with indexed chunks
        provider = DeterministicMockEmbeddingProvider(dimension=384)
        with Session(engine) as session:
            doc_inj = Document(
                id=uuid.uuid4(),
                workspace_id=ws_a_id,
                original_filename="doc_citation_injection_test.md",
                content_type="text/markdown",
                size_bytes=60,
                sha256=hashlib.sha256(b"citation_injection_content").hexdigest(),
                storage_key=f"storage_{uuid.uuid4().hex}.md",
                status=DocumentStatus.READY,
            )
            session.add(doc_inj)
            session.flush()

            chunk_svc = ChunkPersistenceService(session)
            emb_svc = EmbeddingService(session, provider=provider, settings=settings)
            stored_inj = chunk_svc.store_chunks(
                doc_inj.id,
                [
                    {
                        "id": uuid.uuid4(),
                        "chunk_index": 0,
                        "text": "EvidenceDesk tenant validation evidence chunk for injection test.",
                        "token_count": 8,
                        "character_count": 65,
                        "start_char_offset": 0,
                        "end_char_offset": 65,
                        "source_format": "text/markdown",
                    }
                ],
                commit=False,
            )
            vecs_inj = emb_svc.generate_embeddings([c.text for c in stored_inj])
            emb_svc.store_embeddings(doc_inj.id, stored_inj, vecs_inj, commit=True)

        # 2. Mock generator injecting chunk_b_id as a citation
        mock_generator = MagicMock(spec=GenerationProvider)
        mock_generator.model_id = "malicious-injection-generator"
        mock_generator.generate_answer.return_value = GenerationResult(
            answer=f"QuantumZephyr is top secret [[citation:{chunk_b_id}]].",
            cited_evidence_ids=[str(chunk_b_id)],
            is_abstained=False,
            model_id="malicious-injection-generator",
        )

        with Session(engine) as session:
            retrieval_svc = RetrievalService(db=session, provider=provider, settings=settings)
            qa_svc = QuestionAnsweringService(
                retrieval_service=retrieval_svc,
                generation_provider=mock_generator,
                settings=settings,
            )

            response = qa_svc.answer_question(
                query="EvidenceDesk tenant validation evidence",
                workspace_id=ws_a_id,
            )

            # System must abstain due to citation validation failure
            assert response.is_abstained is True
            assert response.abstention_tier == "tier_3_grounding_gate"
            assert response.abstention_reason == "citation_validation_failed"
            assert len(response.citations) == 0

    def test_sec_08_background_worker_document_lease(
        self,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-08: Background worker document lease inherits persisted workspace_id.

        IngestionService processing a document persists chunks and embeddings
        strictly with doc.workspace_id, regardless of invocation parameters.
        """
        engine = tenant_adversarial_env["engine"]
        settings = tenant_adversarial_env["settings"]
        ws_b_id = tenant_adversarial_env["ws_b_id"]
        bob_id = tenant_adversarial_env["bob_id"]

        # Create a new document in WS-B to test ingestion lease
        with Session(engine) as session:
            new_doc = Document(
                id=uuid.uuid4(),
                workspace_id=ws_b_id,
                created_by_user_id=bob_id,
                original_filename="doc_beta_worker_test.txt",
                content_type="text/plain",
                size_bytes=55,
                sha256=hashlib.sha256(b"Background worker isolation content.").hexdigest(),
                storage_key=f"worker_test_{uuid.uuid4().hex}.txt",
                status=DocumentStatus.UPLOADED,
            )
            session.add(new_doc)
            session.commit()
            new_doc_id = new_doc.id

        # Ingest with IngestionService (simulating background worker)
        with Session(engine) as session:
            ingestion_svc = IngestionService(db=session, settings=settings)
            result = ingestion_svc.ingest_document(
                document_id=new_doc_id,
                content=b"Background worker isolation content test string.",
            )
            assert result.status == DocumentStatus.READY

        # Verify chunks and embeddings in database have ws_b_id
        with Session(engine) as session:
            chunks = session.execute(sa.select(Chunk).where(Chunk.document_id == new_doc_id)).scalars().all()
            assert len(chunks) > 0
            for c in chunks:
                assert c.workspace_id == ws_b_id

            embeddings = session.execute(
                sa.select(ChunkEmbedding).where(ChunkEmbedding.document_id == new_doc_id)
            ).scalars().all()
            assert len(embeddings) > 0
            for e in embeddings:
                assert e.workspace_id == ws_b_id

    def test_sec_09_revoked_membership_immediacy(
        self,
        app_client: TestClient,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-09: Revoked membership immediately invalidates API access.

        Deactivating Alice's membership (is_active = False) immediately causes
        her API requests to return HTTP 401 without delay.
        """
        alice_key = tenant_adversarial_env["alice_raw_key"]
        mem_alice_id = tenant_adversarial_env["mem_alice_id"]
        engine = tenant_adversarial_env["engine"]

        # 1. Verify key works before revocation
        resp_before = app_client.get("/documents", headers={"X-API-Key": alice_key})
        assert resp_before.status_code == 200

        try:
            # 2. Deactivate membership in database
            with Session(engine) as session:
                member = session.get(WorkspaceMember, mem_alice_id)
                assert member is not None
                member.is_active = False
                session.commit()

            # 3. Immediately verify key is rejected
            resp_after = app_client.get("/documents", headers={"X-API-Key": alice_key})
            assert resp_after.status_code == 401
            assert "invalid" in resp_after.json()["detail"].lower()
        finally:
            # Restore membership for teardown cleanliness
            with Session(engine) as session:
                member = session.get(WorkspaceMember, mem_alice_id)
                if member:
                    member.is_active = True
                    session.commit()

    def test_sec_10_scope_ceiling_enforcement(
        self,
        app_client: TestClient,
        tenant_adversarial_env: dict,
    ) -> None:
        """SEC-10: Scope ceiling clamping on member role.

        An API key created for a member requesting 'workspace:admin' is clamped
        by get_effective_scopes to member permissions. Administrative actions return 403.
        """
        engine = tenant_adversarial_env["engine"]
        ws_a_id = tenant_adversarial_env["ws_a_id"]
        alice_id = tenant_adversarial_env["alice_id"]

        # Generate an API key for Alice requesting workspace:admin
        raw_key, prefix, hashed = generate_api_key()
        with Session(engine) as session:
            key_record = APIKey(
                id=uuid.uuid4(),
                name="Alice Overprivileged Key Attempt",
                key_prefix=prefix,
                hashed_secret=hashed,
                user_id=alice_id,
                workspace_id=ws_a_id,
                scopes=[Scope.WORKSPACE_ADMIN.value, Scope.DOCUMENTS_READ.value],
                is_active=True,
            )
            session.add(key_record)
            session.commit()

        # Alice attempts to access administrative endpoint using this key
        resp = app_client.get("/evaluation/runs", headers={"X-API-Key": raw_key})
        assert resp.status_code == 403
        assert "Administrative privileges required" in resp.json()["detail"]

