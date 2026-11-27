"""Evaluation corpus seeder for EvidenceDesk.

Coordinates safe, idempotent ingestion of the Dataset V1 Markdown evaluation fixtures
into a dedicated PostgreSQL evaluation database.
"""

from collections.abc import Sequence
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import logging
from pathlib import Path
import time
from typing import Any
import uuid

from pydantic import BaseModel, ConfigDict, Field
import sqlalchemy as sa
from sqlalchemy.engine.url import URL, make_url
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.embeddings.interface import EmbeddingProvider
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.services.document import DocumentService
from app.services.embedding import EmbeddingService
from app.services.ingestion import IngestionService
from app.storage import get_storage_service
from app.storage.interface import StorageService

logger = logging.getLogger(__name__)

# Standard evaluation fixture filenames from Dataset V1
REQUIRED_FIXTURE_FILENAMES: tuple[str, ...] = (
    "architecture_survey.md",
    "operations_runbook.md",
    "platform_reference_manual.md",
    "user_guide.md",
)

# Canonical fixtures directory relative to this module
DEFAULT_FIXTURES_DIR: Path = (
    Path(__file__).resolve().parent.parent.parent
    / "tests"
    / "evaluation"
    / "fixtures"
)


# ==============================================================================
# Exceptions
# ==============================================================================


class EvaluationSeederError(Exception):
    """Base exception for evaluation corpus seeder operational errors."""


class DatabaseSafetyError(EvaluationSeederError):
    """Raised when the target database URL violates safety constraints."""


class MockEmbeddingProviderNotPermittedError(EvaluationSeederError):
    """Raised when a mock embedding provider is used for benchmark corpus seeding."""


# ==============================================================================
# Schemas & Status Types
# ==============================================================================


class FixtureSeedStatus(StrEnum):
    """Execution status for an individual fixture file."""

    CREATED = "created"
    REUSED = "reused"
    REINGESTED = "reingested"
    FAILED = "failed"


class FixtureSeedResult(BaseModel):
    """Result summary for an individual evaluation fixture file."""

    model_config = ConfigDict(frozen=True)

    filename: str = Field(description="Name of the fixture file.")
    sha256: str = Field(description="Hex-encoded SHA-256 content digest.")
    document_id: uuid.UUID | None = Field(default=None, description="Persisted document UUID.")
    status: FixtureSeedStatus = Field(description="Action outcome for the fixture.")
    chunk_count: int = Field(default=0, description="Count of persisted chunks.")
    embedding_count: int = Field(default=0, description="Count of persisted embeddings for the active model.")
    error_message: str | None = Field(default=None, description="Diagnostic error details if failed.")


class CorpusSeedSummary(BaseModel):
    """Aggregated summary of the corpus seeding execution."""

    model_config = ConfigDict(frozen=True)

    target_database: str = Field(description="Target database identifier or masked URL.")
    embedding_model_id: str = Field(description="Model identifier used for embeddings.")
    total_fixtures: int = Field(description="Total fixture files evaluated.")
    created_count: int = Field(default=0, description="Count of newly ingested fixtures.")
    reused_count: int = Field(default=0, description="Count of unchanged fixtures reused without re-embedding.")
    reingested_count: int = Field(default=0, description="Count of updated/incomplete fixtures re-ingested.")
    failed_count: int = Field(default=0, description="Count of fixtures that failed seeding.")
    fixtures: list[FixtureSeedResult] = Field(default_factory=list, description="Per-fixture seed details.")
    duration_seconds: float = Field(description="Total execution wall-clock time in seconds.")


# ==============================================================================
# Database Safety & Sanitization Helpers
# ==============================================================================


def mask_database_url(url: str | URL) -> str:
    """Mask credential information from database URLs for safe logging and reporting."""
    try:
        parsed = make_url(url)
        return parsed.render_as_string(hide_password=True)
    except Exception:
        # Fallback regex masking if URL parsing fails
        import re
        return re.sub(r"://([^:]+):([^@]+)@", r"://\1:***@", str(url))


def validate_evaluation_database_url(
    url: str | URL,
    dev_db_name: str = "evidencedesk",
) -> str:
    """Validate that the target database URL is safe for evaluation seeding.

    Rules:
    1. Must be a valid connection URL.
    2. Dialect must be PostgreSQL (rejects SQLite, MySQL, etc.).
    3. Target database name must be explicitly specified.
    4. Refuses the normal development database 'evidencedesk' or configured dev DB.

    Args:
        url: Connection string or SQLAlchemy URL object.
        dev_db_name: Development database name to refuse.

    Returns:
        The target database name extracted from the URL.

    Raises:
        DatabaseSafetyError: If any safety constraint is violated.
    """
    try:
        parsed = make_url(url)
    except Exception as err:
        raise DatabaseSafetyError(f"Invalid database URL provided: {err}") from err

    masked = mask_database_url(parsed)

    # 1. Enforce PostgreSQL dialect
    backend = parsed.get_backend_name().lower()
    if backend != "postgresql":
        raise DatabaseSafetyError(
            f"Unsupported database dialect '{backend}' in '{masked}'. "
            f"Evaluation corpus seeding strictly requires PostgreSQL with the pgvector extension."
        )

    # 2. Enforce explicit database name
    target_db = parsed.database
    if not target_db or not target_db.strip():
        raise DatabaseSafetyError(
            f"Database URL '{masked}' does not specify a target database name. "
            f"An explicit evaluation database (e.g. 'evidencedesk_eval') is required."
        )

    clean_target = target_db.strip().lower()
    clean_dev = dev_db_name.strip().lower()

    # 3. Refuse the development database
    if clean_target == clean_dev or clean_target == "evidencedesk":
        raise DatabaseSafetyError(
            f"Refusing to seed evaluation corpus into development database '{target_db}'. "
            f"Target database must be an isolated evaluation database (e.g. 'evidencedesk_eval'). "
            f"Target URL: {masked}"
        )

    return target_db


def validate_embedding_provider(
    provider: EmbeddingProvider,
    allow_test_mock: bool = False,
) -> None:
    """Ensure that mock embedding providers are not used for benchmark corpus seeding.

    Args:
        provider: EmbeddingProvider instance to validate.
        allow_test_mock: If True, permits mock providers for isolated offline testing.

    Raises:
        MockEmbeddingProviderNotPermittedError: If a mock provider is supplied without authorization.
    """
    if allow_test_mock:
        return

    cls_name = provider.__class__.__name__
    if cls_name in ("DeterministicMockEmbeddingProvider", "MockEmbeddingProvider") or getattr(provider, "is_mock", False):
        raise MockEmbeddingProviderNotPermittedError(
            f"Mock embedding provider '{cls_name}' is not permitted for benchmark corpus seeding. "
            f"A real embedding provider (e.g. SentenceTransformersEmbeddingProvider) is required "
            f"to generate semantically valid vector representations."
        )

    model_id = getattr(provider, "model_id", "").lower()
    if "mock" in model_id:
        raise MockEmbeddingProviderNotPermittedError(
            f"Mock embedding model '{model_id}' is not permitted for benchmark corpus seeding."
        )


# ==============================================================================
# Corpus Seeder
# ==============================================================================


class EvaluationCorpusSeeder:
    """Manages safe, idempotent ingestion of evaluation fixture documents into PostgreSQL."""

    def __init__(
        self,
        db: Session,
        provider: EmbeddingProvider,
        storage: StorageService | None = None,
        fixtures_dir: Path | str | None = None,
        fixture_filenames: Sequence[str] | None = None,
        target_database_url: str | URL | None = None,
        settings: Settings | None = None,
        allow_test_mock: bool = False,
        bypass_db_check: bool = False,
    ) -> None:
        """Initialize the evaluation corpus seeder with required dependencies.

        Args:
            db: Active SQLAlchemy session.
            provider: EmbeddingProvider for passage vector generation.
            storage: Optional StorageService for raw document bytes.
            fixtures_dir: Path to directory containing the Markdown fixture files.
            fixture_filenames: Optional sequence of fixture filenames (defaults to Dataset V1 files).
            target_database_url: Optional database URL string for safety guard verification.
            settings: Optional application settings.
            allow_test_mock: Flag permitting mock provider for offline unit testing.
            bypass_db_check: Flag permitting non-Postgres sessions for offline unit testing.

        Raises:
            DatabaseSafetyError: If database URL violates safety constraints.
            MockEmbeddingProviderNotPermittedError: If mock provider is supplied without authorization.
            EvaluationSeederError: If fixture files cannot be found.
        """
        self.db = db
        self.provider = provider
        self.settings = settings or get_settings()
        self.allow_test_mock = allow_test_mock
        self.bypass_db_check = bypass_db_check

        # 1. Validate database safety
        self.target_db_name: str = "unknown"
        if not self.bypass_db_check:
            url_to_check = target_database_url
            if url_to_check is None and hasattr(db, "bind") and db.bind is not None:
                url_to_check = getattr(db.bind, "url", None)

            if url_to_check is None:
                raise DatabaseSafetyError(
                    "Explicit target database URL must be provided or bound to the session for safety verification."
                )

            self.target_db_name = validate_evaluation_database_url(
                url=url_to_check,
                dev_db_name=self.settings.POSTGRES_DB,
            )
        else:
            if target_database_url is not None:
                self.target_db_name = mask_database_url(target_database_url)
            else:
                self.target_db_name = "test_isolated_session"

        # 2. Validate embedding provider
        validate_embedding_provider(self.provider, allow_test_mock=self.allow_test_mock)

        # 3. Resolve and verify fixtures directory and filenames
        if fixtures_dir is not None:
            self.fixtures_dir = Path(fixtures_dir)
        else:
            self.fixtures_dir = DEFAULT_FIXTURES_DIR

        self.fixture_filenames: tuple[str, ...] = (
            tuple(fixture_filenames) if fixture_filenames is not None else REQUIRED_FIXTURE_FILENAMES
        )

        self._verify_fixtures_exist()

        # 4. Construct service dependencies using existing components
        self.storage = storage or get_storage_service(self.settings)
        self.document_service = DocumentService(
            db=self.db,
            storage=self.storage,
            settings=self.settings,
        )
        self.embedding_service = EmbeddingService(
            db=self.db,
            provider=self.provider,
            settings=self.settings,
        )
        self.ingestion_service = IngestionService(
            db=self.db,
            storage=self.storage,
            embedding_service=self.embedding_service,
            settings=self.settings,
        )

    def _verify_fixtures_exist(self) -> None:
        """Verify that all required evaluation fixtures are present on disk."""
        if not self.fixtures_dir.is_dir():
            raise EvaluationSeederError(
                f"Evaluation fixtures directory does not exist: '{self.fixtures_dir.resolve()}'"
            )

        missing = [
            fn for fn in self.fixture_filenames
            if not (self.fixtures_dir / fn).is_file()
        ]
        if missing:
            raise EvaluationSeederError(
                f"Missing required evaluation fixture files in '{self.fixtures_dir.resolve()}': {missing}"
            )

    def seed(self) -> CorpusSeedSummary:
        """Execute safe, idempotent seeding of all Dataset V1 fixtures.

        Returns:
            CorpusSeedSummary detailing created, reused, re-ingested, and failed fixtures.
        """
        t_start = time.perf_counter()
        results: list[FixtureSeedResult] = []

        logger.info(
            "Starting evaluation corpus seeding: target_db=%s, model=%s, fixtures_dir=%s",
            self.target_db_name,
            self.provider.model_id,
            self.fixtures_dir,
        )

        # Iterate over deterministic sorted list of unique fixture filenames
        seen_filenames: set[str] = set()
        for filename in sorted(self.fixture_filenames):
            if filename in seen_filenames:
                continue
            seen_filenames.add(filename)

            fixture_path = self.fixtures_dir / filename
            fixture_res = self._seed_fixture(fixture_path)
            results.append(fixture_res)

        created_cnt = sum(1 for r in results if r.status == FixtureSeedStatus.CREATED)
        reused_cnt = sum(1 for r in results if r.status == FixtureSeedStatus.REUSED)
        reingested_cnt = sum(1 for r in results if r.status == FixtureSeedStatus.REINGESTED)
        failed_cnt = sum(1 for r in results if r.status == FixtureSeedStatus.FAILED)
        duration = time.perf_counter() - t_start

        logger.info(
            "Evaluation corpus seeding finished in %.2fs: total=%d, created=%d, reused=%d, reingested=%d, failed=%d",
            duration,
            len(results),
            created_cnt,
            reused_cnt,
            reingested_cnt,
            failed_cnt,
        )

        return CorpusSeedSummary(
            target_database=self.target_db_name,
            embedding_model_id=self.provider.model_id,
            total_fixtures=len(results),
            created_count=created_cnt,
            reused_count=reused_cnt,
            reingested_count=reingested_cnt,
            failed_count=failed_cnt,
            fixtures=results,
            duration_seconds=round(duration, 4),
        )

    def _seed_fixture(self, path: Path) -> FixtureSeedResult:
        """Process a single fixture file with content hash verification and idempotent reuse."""
        filename = path.name
        try:
            file_bytes = path.read_bytes()
        except Exception as err:
            logger.error("Failed to read fixture file '%s': %s", filename, err)
            return FixtureSeedResult(
                filename=filename,
                sha256="",
                document_id=None,
                status=FixtureSeedStatus.FAILED,
                error_message=f"Could not read fixture file: {err}",
            )

        file_sha256 = hashlib.sha256(file_bytes).hexdigest()

        try:
            # Query existing document records by original_filename deterministically
            existing_docs = (
                self.db.query(Document)
                .filter(Document.original_filename == filename)
                .order_by(Document.created_at.asc())
                .all()
            )
            existing_doc = existing_docs[0] if existing_docs else None
            if len(existing_docs) > 1 and existing_doc is not None:
                logger.warning(
                    "Found %d documents with filename '%s'. Using primary document %s.",
                    len(existing_docs),
                    filename,
                    existing_doc.id,
                )

            # Case A: Document exists with matching SHA-256 and READY status
            if existing_doc is not None and existing_doc.sha256 == file_sha256 and existing_doc.status == DocumentStatus.READY:
                # Verify that chunks and embeddings are complete and uncorrupted
                chunk_cnt = self.db.query(Chunk).filter(Chunk.document_id == existing_doc.id).count()
                emb_cnt = (
                    self.db.query(ChunkEmbedding)
                    .filter(
                        ChunkEmbedding.document_id == existing_doc.id,
                        ChunkEmbedding.model_id == self.provider.model_id,
                    )
                    .count()
                )

                if chunk_cnt > 0 and emb_cnt == chunk_cnt:
                    logger.info(
                        "Fixture '%s' is up to date and fully indexed (chunks=%d, embeddings=%d). Reusing existing document %s.",
                        filename,
                        chunk_cnt,
                        emb_cnt,
                        existing_doc.id,
                    )
                    return FixtureSeedResult(
                        filename=filename,
                        sha256=file_sha256,
                        document_id=existing_doc.id,
                        status=FixtureSeedStatus.REUSED,
                        chunk_count=chunk_cnt,
                        embedding_count=emb_cnt,
                    )

            # Case B: Document exists but content changed or chunks/embeddings incomplete
            if existing_doc is not None:
                logger.info(
                    "Fixture '%s' exists (id=%s) but is incomplete or modified (status=%s, hash_match=%s). Re-ingesting.",
                    filename,
                    existing_doc.id,
                    existing_doc.status.value,
                    existing_doc.sha256 == file_sha256,
                )
                # Synchronize raw storage file content and metadata
                try:
                    new_storage_key = self.storage.save(
                        file_bytes,
                        content_type="text/markdown",
                        original_filename=filename,
                    )
                    existing_doc.storage_key = new_storage_key
                except Exception:
                    pass

                existing_doc.sha256 = file_sha256
                existing_doc.size_bytes = len(file_bytes)
                existing_doc.content_type = "text/markdown"
                self.db.commit()

                ingest_res = self.ingestion_service.ingest_document(existing_doc.id, content=file_bytes)
                actual_chunks = len(ingest_res.chunks)
                actual_embs = len(ingest_res.embeddings)

                if actual_chunks == 0 or actual_embs != actual_chunks or ingest_res.status != DocumentStatus.READY:
                    return FixtureSeedResult(
                        filename=filename,
                        sha256=file_sha256,
                        document_id=existing_doc.id,
                        status=FixtureSeedStatus.FAILED,
                        chunk_count=actual_chunks,
                        embedding_count=actual_embs,
                        error_message="Incomplete chunks or embeddings after re-ingestion.",
                    )

                return FixtureSeedResult(
                    filename=filename,
                    sha256=file_sha256,
                    document_id=existing_doc.id,
                    status=FixtureSeedStatus.REINGESTED,
                    chunk_count=actual_chunks,
                    embedding_count=actual_embs,
                )

            # Case C: First-time ingestion of new fixture
            logger.info("Creating new document record for fixture '%s'.", filename)
            doc = self.document_service.create_document(
                content=file_bytes,
                original_filename=filename,
                content_type="text/markdown",
            )

            ingest_res = self.ingestion_service.ingest_document(doc.id, content=file_bytes)
            actual_chunks = len(ingest_res.chunks)
            actual_embs = len(ingest_res.embeddings)

            if actual_chunks == 0 or actual_embs != actual_chunks or ingest_res.status != DocumentStatus.READY:
                return FixtureSeedResult(
                    filename=filename,
                    sha256=file_sha256,
                    document_id=doc.id,
                    status=FixtureSeedStatus.FAILED,
                    chunk_count=actual_chunks,
                    embedding_count=actual_embs,
                    error_message="Incomplete chunks or embeddings after initial ingestion.",
                )

            return FixtureSeedResult(
                filename=filename,
                sha256=file_sha256,
                document_id=doc.id,
                status=FixtureSeedStatus.CREATED,
                chunk_count=actual_chunks,
                embedding_count=actual_embs,
            )

        except Exception as exc:
            logger.error("Seeding failed for fixture '%s': %s", filename, exc, exc_info=True)
            self.db.rollback()
            return FixtureSeedResult(
                filename=filename,
                sha256=file_sha256,
                document_id=None,
                status=FixtureSeedStatus.FAILED,
                error_message=str(exc),
            )
