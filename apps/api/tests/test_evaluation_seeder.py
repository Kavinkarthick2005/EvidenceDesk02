"""Focused offline unit tests for the safe, idempotent evaluation corpus seeder (Stage 8.2B).

Verifies:
1. Target database URL safety validation (rejects SQLite, dev DB 'evidencedesk', and unsupported dialects).
2. Credential masking (ensures passwords and secrets are never printed in error messages).
3. Mock embedding provider rejection (rejects deterministic mock unless explicitly authorized for tests).
4. Fixture discovery and missing-file handling (validates all four Dataset V1 Markdown files).
5. Initial ingestion of fixtures (creates Document, Chunk, and ChunkEmbedding rows).
6. Idempotent re-execution (reuses unchanged READY documents with zero duplicate rows).
7. Safe re-ingestion upon content modification (replaces chunks/embeddings atomically).
8. Safe re-ingestion upon incomplete chunks/embeddings (restores missing embeddings).
9. Deterministic handling of duplicate content across files and duplicate database rows.
10. Accurate structured results and diagnostic failure reporting.
"""

from collections.abc import Generator
import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.embeddings.interface import EmbeddingProvider
from app.embeddings.mock import DeterministicMockEmbeddingProvider
from app.evaluation.seeder import (
    DEFAULT_FIXTURES_DIR,
    REQUIRED_FIXTURE_FILENAMES,
    CorpusSeedSummary,
    DatabaseSafetyError,
    EvaluationCorpusSeeder,
    EvaluationSeederError,
    FixtureSeedResult,
    FixtureSeedStatus,
    MockEmbeddingProviderNotPermittedError,
    mask_database_url,
    validate_embedding_provider,
    validate_evaluation_database_url,
)
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.storage.local import LocalStorageService


# ==============================================================================
# Test Fixtures & Dummy Providers
# ==============================================================================


class DummyProductionEmbeddingProvider(EmbeddingProvider):
    """Dummy provider simulating a production embedding model for safety checks."""

    @property
    def model_id(self) -> str:
        return "BAAI/bge-small-en-v1.5"

    @property
    def dimension(self) -> int:
        return 384

    @property
    def max_sequence_length(self) -> int:
        return 512

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        # Fast deterministic unit-length vector for offline testing
        return [[0.0] * 383 + [1.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 383 + [1.0]


@pytest.fixture
def sqlite_engine() -> Generator[sa.Engine, None, None]:
    """Provide an in-memory SQLite engine with PRAGMA foreign_keys=ON and all models created."""
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=sa.pool.StaticPool,
    )

    @sa.event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection: Any, connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(sqlite_engine: sa.Engine) -> Generator[Session, None, None]:
    """Provide a scoped session bound to the in-memory SQLite engine."""
    with Session(sqlite_engine) as session:
        yield session


@pytest.fixture
def test_storage(tmp_path: Path) -> LocalStorageService:
    """Provide an isolated LocalStorageService inside a temporary directory."""
    return LocalStorageService(root_dir=tmp_path / "storage", max_size_mb=10)


@pytest.fixture
def test_provider() -> DeterministicMockEmbeddingProvider:
    """Provide a deterministic mock provider for fast offline tests."""
    return DeterministicMockEmbeddingProvider(model_id="bge-small-test-384")


# ==============================================================================
# 1. Database Safety & URL Validation Tests
# ==============================================================================


class TestDatabaseSafety:
    """Tests ensuring target evaluation database URLs are strictly validated."""

    def test_validate_url_rejects_sqlite(self) -> None:
        """Reject SQLite connection URLs for benchmark seeding."""
        with pytest.raises(DatabaseSafetyError) as exc_info:
            validate_evaluation_database_url("sqlite:///:memory:")
        assert "Unsupported database dialect 'sqlite'" in str(exc_info.value)
        assert "pgvector" in str(exc_info.value)

        with pytest.raises(DatabaseSafetyError) as exc_info2:
            validate_evaluation_database_url("sqlite:///app.db")
        assert "Unsupported database dialect 'sqlite'" in str(exc_info2.value)

    def test_validate_url_rejects_unsupported_dialects(self) -> None:
        """Reject MySQL and other non-PostgreSQL dialects."""
        with pytest.raises(DatabaseSafetyError) as exc_info:
            validate_evaluation_database_url("mysql+pymysql://user:pass@localhost:3306/evidencedesk_eval")
        assert "Unsupported database dialect 'mysql'" in str(exc_info.value)

    def test_validate_url_rejects_development_database(self) -> None:
        """Refuse to run against the production/development database 'evidencedesk'."""
        with pytest.raises(DatabaseSafetyError) as exc_info:
            validate_evaluation_database_url(
                "postgresql://user:secret@localhost:5432/evidencedesk",
                dev_db_name="evidencedesk",
            )
        assert "Refusing to seed evaluation corpus into development database 'evidencedesk'" in str(exc_info.value)
        assert "secret" not in str(exc_info.value)  # Ensure password is masked

    def test_validate_url_rejects_custom_dev_database(self) -> None:
        """Refuse to run against the configured dev_db_name if different from default."""
        with pytest.raises(DatabaseSafetyError) as exc_info:
            validate_evaluation_database_url(
                "postgresql+psycopg://user:pass@localhost:5432/custom_dev_db",
                dev_db_name="custom_dev_db",
            )
        assert "Refusing to seed evaluation corpus into development database 'custom_dev_db'" in str(exc_info.value)

    def test_validate_url_rejects_empty_database_name(self) -> None:
        """Refuse URLs missing an explicit database name."""
        with pytest.raises(DatabaseSafetyError) as exc_info:
            validate_evaluation_database_url("postgresql://user:pass@localhost:5432/")
        assert "does not specify a target database name" in str(exc_info.value)

    def test_validate_url_rejects_malformed_url(self) -> None:
        """Refuse completely invalid URL strings."""
        with pytest.raises(DatabaseSafetyError) as exc_info:
            validate_evaluation_database_url("not-a-valid-url")
        assert "Invalid database URL" in str(exc_info.value) or "Unsupported database dialect" in str(exc_info.value)

    def test_validate_url_accepts_valid_evaluation_databases(self) -> None:
        """Accept valid PostgreSQL URLs specifying an evaluation database."""
        db_name = validate_evaluation_database_url(
            "postgresql+psycopg://user:secret@localhost:5432/evidencedesk_eval",
            dev_db_name="evidencedesk",
        )
        assert db_name == "evidencedesk_eval"

        db_name2 = validate_evaluation_database_url(
            "postgresql://postgres:secret@db:5432/benchmark_corpus_v1",
            dev_db_name="evidencedesk",
        )
        assert db_name2 == "benchmark_corpus_v1"

    def test_credentials_masked_in_all_outputs(self) -> None:
        """Verify password credentials are never exposed in error messages."""
        secret_password = "super_confidential_password_12345"
        raw_url = f"postgresql://eval_user:{secret_password}@localhost:5432/evidencedesk"

        with pytest.raises(DatabaseSafetyError) as exc_info:
            validate_evaluation_database_url(raw_url, dev_db_name="evidencedesk")

        error_message = str(exc_info.value)
        assert secret_password not in error_message
        assert "***" in error_message

    def test_mask_database_url_helper(self) -> None:
        """Verify mask_database_url masks credentials properly."""
        masked = mask_database_url("postgresql+psycopg://myuser:secret123@host:5432/mydb")
        assert "secret123" not in masked
        assert "***" in masked
        assert "myuser" in masked


# ==============================================================================
# 2. Embedding Provider Validation Tests
# ==============================================================================


class TestEmbeddingProviderSafety:
    """Tests ensuring mock embedding providers are rejected for benchmark seeding."""

    def test_mock_provider_rejected_by_default(self) -> None:
        """Deterministic mock provider raises error when allow_test_mock is False."""
        mock_provider = DeterministicMockEmbeddingProvider()
        with pytest.raises(MockEmbeddingProviderNotPermittedError) as exc_info:
            validate_embedding_provider(mock_provider, allow_test_mock=False)
        assert "Mock embedding provider" in str(exc_info.value)
        assert "SentenceTransformersEmbeddingProvider" in str(exc_info.value)

    def test_mock_model_id_rejected_by_default(self) -> None:
        """Provider with 'mock' in model_id raises error when allow_test_mock is False."""
        class SneakyProvider(EmbeddingProvider):
            @property
            def model_id(self) -> str:
                return "custom-mock-model-384"

            @property
            def dimension(self) -> int:
                return 384

            @property
            def max_sequence_length(self) -> int:
                return 512

            def embed_passages(self, texts: list[str]) -> list[list[float]]:
                return [[0.0] * 384 for _ in texts]

            def embed_query(self, text: str) -> list[float]:
                return [0.0] * 384

        with pytest.raises(MockEmbeddingProviderNotPermittedError) as exc_info:
            validate_embedding_provider(SneakyProvider(), allow_test_mock=False)
        assert "Mock embedding model" in str(exc_info.value)

    def test_mock_provider_permitted_when_authorized_for_tests(self) -> None:
        """Mock provider is accepted when allow_test_mock=True."""
        mock_provider = DeterministicMockEmbeddingProvider()
        # Should not raise
        validate_embedding_provider(mock_provider, allow_test_mock=True)

    def test_production_provider_passes_validation(self) -> None:
        """Production provider passes validation with allow_test_mock=False."""
        prod_provider = DummyProductionEmbeddingProvider()
        validate_embedding_provider(prod_provider, allow_test_mock=False)

    def test_seeder_init_rejects_mock_provider_by_default(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
    ) -> None:
        """EvaluationCorpusSeeder raises MockEmbeddingProviderNotPermittedError on init."""
        mock_provider = DeterministicMockEmbeddingProvider()
        with pytest.raises(MockEmbeddingProviderNotPermittedError):
            EvaluationCorpusSeeder(
                db=db_session,
                provider=mock_provider,
                storage=test_storage,
                bypass_db_check=True,
                allow_test_mock=False,
            )

    def test_seeder_init_rejects_unbound_session_without_explicit_url(
        self,
        test_storage: LocalStorageService,
    ) -> None:
        """EvaluationCorpusSeeder rejects initialization if database safety cannot be verified."""
        mock_db = MagicMock(spec=Session)
        mock_db.bind = None

        with pytest.raises(DatabaseSafetyError) as exc_info:
            EvaluationCorpusSeeder(
                db=mock_db,
                provider=DummyProductionEmbeddingProvider(),
                storage=test_storage,
                target_database_url=None,
                bypass_db_check=False,
            )
        assert "Explicit target database URL must be provided" in str(exc_info.value)


# ==============================================================================
# 3. Fixture Discovery & Missing-File Handling Tests
# ==============================================================================


class TestFixtureDiscovery:
    """Tests verifying discovery of Dataset V1 Markdown fixtures."""

    def test_canonical_fixtures_directory_contains_all_files(self) -> None:
        """Ensure DEFAULT_FIXTURES_DIR exists and contains the four Dataset V1 files."""
        assert DEFAULT_FIXTURES_DIR.is_dir()
        for filename in REQUIRED_FIXTURE_FILENAMES:
            file_path = DEFAULT_FIXTURES_DIR / filename
            assert file_path.is_file(), f"Missing fixture file: {file_path}"
            assert file_path.stat().st_size > 0, f"Fixture file is empty: {file_path}"

    def test_missing_fixtures_directory_raises(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
        tmp_path: Path,
    ) -> None:
        """EvaluationCorpusSeeder raises EvaluationSeederError if directory does not exist."""
        non_existent_dir = tmp_path / "does_not_exist"
        with pytest.raises(EvaluationSeederError) as exc_info:
            EvaluationCorpusSeeder(
                db=db_session,
                provider=DummyProductionEmbeddingProvider(),
                storage=test_storage,
                fixtures_dir=non_existent_dir,
                bypass_db_check=True,
                allow_test_mock=True,
            )
        assert "Evaluation fixtures directory does not exist" in str(exc_info.value)

    def test_missing_fixture_files_raises(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
        tmp_path: Path,
    ) -> None:
        """EvaluationCorpusSeeder raises EvaluationSeederError if any required fixture is missing."""
        partial_fixtures_dir = tmp_path / "partial_fixtures"
        partial_fixtures_dir.mkdir()
        # Create only 2 of the 4 files
        (partial_fixtures_dir / "architecture_survey.md").write_text("# Survey\nContent", encoding="utf-8")
        (partial_fixtures_dir / "user_guide.md").write_text("# User Guide\nContent", encoding="utf-8")

        with pytest.raises(EvaluationSeederError) as exc_info:
            EvaluationCorpusSeeder(
                db=db_session,
                provider=DummyProductionEmbeddingProvider(),
                storage=test_storage,
                fixtures_dir=partial_fixtures_dir,
                bypass_db_check=True,
                allow_test_mock=True,
            )
        assert "Missing required evaluation fixture files" in str(exc_info.value)
        assert "operations_runbook.md" in str(exc_info.value)
        assert "platform_reference_manual.md" in str(exc_info.value)


# ==============================================================================
# 4. Corpus Seeder End-to-End Lifecycle & Idempotency Tests
# ==============================================================================


class TestEvaluationCorpusSeederLifecycle:
    """Comprehensive tests for initial creation, idempotent reuse, and re-ingestion."""

    def test_initial_seeding_creates_all_four_fixtures(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
        test_provider: DeterministicMockEmbeddingProvider,
    ) -> None:
        """Seed all 4 real Dataset V1 fixtures into an empty database."""
        seeder = EvaluationCorpusSeeder(
            db=db_session,
            provider=test_provider,
            storage=test_storage,
            fixtures_dir=DEFAULT_FIXTURES_DIR,
            bypass_db_check=True,
            allow_test_mock=True,
        )

        summary = seeder.seed()

        assert isinstance(summary, CorpusSeedSummary)
        assert summary.total_fixtures == 4
        assert summary.created_count == 4
        assert summary.reused_count == 0
        assert summary.reingested_count == 0
        assert summary.failed_count == 0
        assert summary.embedding_model_id == test_provider.model_id
        assert summary.duration_seconds > 0

        # Verify database records
        docs = db_session.query(Document).all()
        assert len(docs) == 4

        chunks = db_session.query(Chunk).all()
        assert len(chunks) > 0

        embeddings = db_session.query(ChunkEmbedding).all()
        assert len(embeddings) == len(chunks)

        for result in summary.fixtures:
            assert result.status == FixtureSeedStatus.CREATED
            assert result.document_id is not None
            assert result.chunk_count > 0
            assert result.embedding_count == result.chunk_count
            assert result.error_message is None

    def test_idempotent_seeding_reuses_unchanged_fixtures(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
        test_provider: DeterministicMockEmbeddingProvider,
    ) -> None:
        """Second run of seeder on unchanged fixtures reuses documents without creating new rows."""
        seeder = EvaluationCorpusSeeder(
            db=db_session,
            provider=test_provider,
            storage=test_storage,
            fixtures_dir=DEFAULT_FIXTURES_DIR,
            bypass_db_check=True,
            allow_test_mock=True,
        )

        # 1. Initial run
        summary1 = seeder.seed()
        assert summary1.created_count == 4

        doc_count_before = db_session.query(Document).count()
        chunk_count_before = db_session.query(Chunk).count()
        emb_count_before = db_session.query(ChunkEmbedding).count()

        # 2. Idempotent second run
        summary2 = seeder.seed()

        assert summary2.total_fixtures == 4
        assert summary2.created_count == 0
        assert summary2.reused_count == 4
        assert summary2.reingested_count == 0
        assert summary2.failed_count == 0

        for result in summary2.fixtures:
            assert result.status == FixtureSeedStatus.REUSED
            assert result.chunk_count > 0
            assert result.embedding_count == result.chunk_count

        # Verify no duplicate rows were created in the database
        assert db_session.query(Document).count() == doc_count_before
        assert db_session.query(Chunk).count() == chunk_count_before
        assert db_session.query(ChunkEmbedding).count() == emb_count_before

    def test_reingests_when_fixture_content_changed(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
        test_provider: DeterministicMockEmbeddingProvider,
        tmp_path: Path,
    ) -> None:
        """When fixture file content changes, seeder re-ingests and updates chunks/embeddings."""
        fixtures_dir = tmp_path / "custom_fixtures"
        fixtures_dir.mkdir()
        file_path = fixtures_dir / "user_guide.md"
        file_path.write_text("# Original User Guide\nThis is the initial text.", encoding="utf-8")

        seeder = EvaluationCorpusSeeder(
            db=db_session,
            provider=test_provider,
            storage=test_storage,
            fixtures_dir=fixtures_dir,
            fixture_filenames=("user_guide.md",),
            bypass_db_check=True,
            allow_test_mock=True,
        )

        # 1. Initial creation
        summary1 = seeder.seed()
        assert summary1.created_count == 1
        initial_doc = db_session.query(Document).filter(Document.original_filename == "user_guide.md").one()
        initial_sha256 = initial_doc.sha256
        initial_doc_id = initial_doc.id

        # 2. Modify content on disk with explicit bytes
        new_content_bytes = (
            b"# Updated User Guide\n\n"
            b"This is brand new content with multiple sections.\n\n"
            b"## Section Two\nAdditional paragraphs with details."
        )
        file_path.write_bytes(new_content_bytes)
        expected_new_hash = hashlib.sha256(new_content_bytes).hexdigest()

        # 3. Seed again
        summary2 = seeder.seed()

        assert summary2.total_fixtures == 1
        assert summary2.created_count == 0
        assert summary2.reused_count == 0
        assert summary2.reingested_count == 1
        assert summary2.failed_count == 0

        result = summary2.fixtures[0]
        assert result.status == FixtureSeedStatus.REINGESTED
        assert result.sha256 == expected_new_hash
        assert result.document_id == initial_doc_id

        # Document record was updated in place with new hash
        db_session.refresh(initial_doc)
        assert initial_doc.sha256 == expected_new_hash
        assert initial_doc.sha256 != initial_sha256
        assert initial_doc.status == DocumentStatus.READY

    def test_reingests_when_embeddings_incomplete(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
        test_provider: DeterministicMockEmbeddingProvider,
        tmp_path: Path,
    ) -> None:
        """When document chunks or embeddings are incomplete, seeder safely re-ingests."""
        fixtures_dir = tmp_path / "custom_fixtures"
        fixtures_dir.mkdir()
        file_path = fixtures_dir / "user_guide.md"
        file_path.write_text("# User Guide\nSome text content to chunk and embed.", encoding="utf-8")

        seeder = EvaluationCorpusSeeder(
            db=db_session,
            provider=test_provider,
            storage=test_storage,
            fixtures_dir=fixtures_dir,
            fixture_filenames=("user_guide.md",),
            bypass_db_check=True,
            allow_test_mock=True,
        )

        # 1. Initial ingestion
        summary1 = seeder.seed()
        assert summary1.created_count == 1

        # 2. Simulate incomplete/corrupted embeddings (e.g. deletion of embedding records)
        doc = db_session.query(Document).filter(Document.original_filename == "user_guide.md").one()
        db_session.query(ChunkEmbedding).filter(ChunkEmbedding.document_id == doc.id).delete()
        db_session.commit()

        # Verify embeddings are currently 0
        emb_count_before = db_session.query(ChunkEmbedding).filter(ChunkEmbedding.document_id == doc.id).count()
        assert emb_count_before == 0

        # 3. Seed again (content on disk unchanged, but database was incomplete)
        summary2 = seeder.seed()

        assert summary2.reingested_count == 1
        assert summary2.fixtures[0].status == FixtureSeedStatus.REINGESTED

        # Verify embeddings were restored
        emb_count_after = db_session.query(ChunkEmbedding).filter(ChunkEmbedding.document_id == doc.id).count()
        chunk_count_after = db_session.query(Chunk).filter(Chunk.document_id == doc.id).count()
        assert emb_count_after > 0
        assert emb_count_after == chunk_count_after

    def test_duplicate_content_across_different_files(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
        test_provider: DeterministicMockEmbeddingProvider,
        tmp_path: Path,
    ) -> None:
        """Two files with identical content are deterministically tracked as distinct documents."""
        fixtures_dir = tmp_path / "duplicate_content_dir"
        fixtures_dir.mkdir()
        identical_content = "# Shared Architecture\nIdentical payload in both files."
        (fixtures_dir / "doc_one.md").write_text(identical_content, encoding="utf-8")
        (fixtures_dir / "doc_two.md").write_text(identical_content, encoding="utf-8")

        seeder = EvaluationCorpusSeeder(
            db=db_session,
            provider=test_provider,
            storage=test_storage,
            fixtures_dir=fixtures_dir,
            fixture_filenames=("doc_one.md", "doc_two.md"),
            bypass_db_check=True,
            allow_test_mock=True,
        )

        # 1. Initial run creates both
        summary1 = seeder.seed()
        assert summary1.created_count == 2
        assert len(db_session.query(Document).all()) == 2

        # 2. Second run reuses both
        summary2 = seeder.seed()
        assert summary2.reused_count == 2
        assert summary2.created_count == 0

    def test_duplicate_db_records_deterministic_selection(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
        test_provider: DeterministicMockEmbeddingProvider,
        tmp_path: Path,
    ) -> None:
        """When duplicate rows exist in DB for same filename, seeder deterministically uses oldest."""
        fixtures_dir = tmp_path / "custom_fixtures"
        fixtures_dir.mkdir()
        content = "# Fixture Content\nSample documentation."
        (fixtures_dir / "user_guide.md").write_text(content, encoding="utf-8")

        seeder = EvaluationCorpusSeeder(
            db=db_session,
            provider=test_provider,
            storage=test_storage,
            fixtures_dir=fixtures_dir,
            fixture_filenames=("user_guide.md",),
            bypass_db_check=True,
            allow_test_mock=True,
        )
        summary = seeder.seed()
        assert summary.created_count == 1
        primary_doc = db_session.query(Document).filter(Document.original_filename == "user_guide.md").one()

        # Insert a synthetic duplicate record with the same filename
        dup_doc = Document(
            id=uuid.uuid4(),
            original_filename="user_guide.md",
            content_type="text/markdown",
            size_bytes=len(content.encode("utf-8")),
            sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            storage_key="dummy_key",
            status=DocumentStatus.READY,
        )
        db_session.add(dup_doc)
        db_session.commit()

        # Seed again - should deterministically use primary_doc and report REUSED
        summary2 = seeder.seed()
        assert summary2.reused_count == 1
        assert summary2.fixtures[0].document_id == primary_doc.id

    def test_unreadable_file_reports_failure_without_halting(
        self,
        db_session: Session,
        test_storage: LocalStorageService,
        test_provider: DeterministicMockEmbeddingProvider,
        tmp_path: Path,
    ) -> None:
        """An unreadable or error-producing fixture file is reported as FAILED without halting."""
        fixtures_dir = tmp_path / "faulty_fixtures"
        fixtures_dir.mkdir()
        (fixtures_dir / "good.md").write_text("# Good Document\nValid content.", encoding="utf-8")
        (fixtures_dir / "bad.md").write_text("# Bad Document\nValid content.", encoding="utf-8")

        seeder = EvaluationCorpusSeeder(
            db=db_session,
            provider=test_provider,
            storage=test_storage,
            fixtures_dir=fixtures_dir,
            fixture_filenames=("good.md", "bad.md"),
            bypass_db_check=True,
            allow_test_mock=True,
        )

        # Mock Path.read_bytes to simulate an I/O read failure for bad.md
        original_read_bytes = Path.read_bytes

        def mock_read_bytes(self: Path) -> bytes:
            if self.name == "bad.md":
                raise PermissionError("Access denied to bad.md")
            return original_read_bytes(self)

        with patch.object(Path, "read_bytes", mock_read_bytes):
            summary = seeder.seed()

        assert summary.total_fixtures == 2
        assert summary.created_count == 1
        assert summary.failed_count == 1

        failed_res = next(r for r in summary.fixtures if r.filename == "bad.md")
        assert failed_res.status == FixtureSeedStatus.FAILED
        assert "Access denied" in (failed_res.error_message or "")

        good_res = next(r for r in summary.fixtures if r.filename == "good.md")
        assert good_res.status == FixtureSeedStatus.CREATED
