"""Unit and deterministic integration tests for PostgreSQL full-text lexical retrieval (Stage 8.2C).

Verifies:
1. Migration 0006 structure, revisions, and reversible upgrade/downgrade.
2. Chunk model full-text search vector (`tsv`) column registration.
3. Lexical ranking and deterministic tie-breaking (relevance DESC, document_id ASC, chunk_index ASC).
4. Strict filtering to READY documents only (UPLOADED, PROCESSING, FAILED excluded).
5. Document UUID scoping filters.
6. Safe handling of empty, whitespace-only, and punctuation-only queries (zero errors).
7. Safe handling of PostgreSQL full-text syntax characters (&, |, !, :, *, (), <>, quotes).
8. Candidate count (top_k) bounding and validation.
9. Score threshold validation and filtering.
10. Compatibility with existing retrieval contracts (isinstance(chunk, RetrievedChunk)).
11. Verification that production RetrievalService remains dense-only.
"""

from collections.abc import Generator
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
from typing import Any
import uuid

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.embeddings.mock import DeterministicMockEmbeddingProvider
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.schemas.retrieval import (
    LexicalRetrievalRequest,
    LexicalRetrievalResponse,
    LexicalRetrievedChunk,
    RetrievedChunk,
)
from app.services.exceptions import (
    InvalidQueryError,
    InvalidScoreThresholdError,
    InvalidTopKError,
    RetrievalError,
)
from app.services.lexical import LexicalRetrievalService, register_sqlite_fulltext_functions
from app.services.retrieval import RetrievalService

MIGRATION_0006_PATH = (
    Path(__file__).parent.parent
    / "alembic"
    / "versions"
    / "0006_add_chunks_full_text_search.py"
)


import json
import sqlite3

# Register sqlite adapter for list so in-memory SQLite tests can handle vector JSON
sqlite3.register_adapter(list, json.dumps)


# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture
def sqlite_engine() -> Generator[sa.Engine, None, None]:
    """Provide an in-memory SQLite engine with foreign keys and registered full-text functions."""
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=sa.pool.StaticPool,
    )

    @sa.event.listens_for(engine, "connect")
    def setup_sqlite_connection(conn: Any, _record: Any) -> None:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
        register_sqlite_fulltext_functions(conn)

        def sqlite_cosine_distance(vec_a: str | list[float], vec_b: str | list[float]) -> float:
            if isinstance(vec_a, str):
                vec_a = json.loads(vec_a)
            if isinstance(vec_b, str):
                vec_b = json.loads(vec_b)
            dot = sum(x * y for x, y in zip(vec_a, vec_b, strict=True))
            return 1.0 - dot

        conn.create_function("cosine_distance", 2, sqlite_cosine_distance)

    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(sqlite_engine: sa.Engine) -> Generator[Session, None, None]:
    """Provide a scoped session bound to the in-memory SQLite engine."""
    with Session(sqlite_engine) as session:
        yield session


@pytest.fixture
def lexical_service(db_session: Session) -> LexicalRetrievalService:
    """Provide a LexicalRetrievalService instance bound to the test session."""
    return LexicalRetrievalService(db=db_session)


def _create_test_document(
    db: Session,
    filename: str = "doc.md",
    status: DocumentStatus = DocumentStatus.READY,
) -> Document:
    """Helper creating a test document record."""
    doc = Document(
        id=uuid.uuid4(),
        original_filename=filename,
        content_type="text/markdown",
        size_bytes=500,
        sha256="b" * 64,
        storage_key=f"storage/{filename}",
        status=status,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def _create_test_chunk(
    db: Session,
    document: Document,
    chunk_index: int,
    text: str,
    heading: str | None = None,
) -> Chunk:
    """Helper creating a test chunk record."""
    chunk = Chunk(
        id=uuid.uuid4(),
        document_id=document.id,
        chunk_index=chunk_index,
        text=text,
        token_count=len(text.split()),
        character_count=len(text),
        start_char_offset=0,
        end_char_offset=len(text),
        source_format="text/markdown",
        heading=heading,
    )
    db.add(chunk)
    db.commit()
    db.refresh(chunk)
    return chunk


# ==============================================================================
# 1. Migration Structure & Reversibility Tests
# ==============================================================================


class TestLexicalMigration:
    """Tests verifying migration 0006 for full-text search."""

    def test_migration_0006_metadata_and_chain(self) -> None:
        """Verify migration 0006 revision IDs and predecessor link."""
        assert MIGRATION_0006_PATH.is_file(), f"Migration file missing at {MIGRATION_0006_PATH}"

        spec = importlib.util.spec_from_file_location("migration_0006", MIGRATION_0006_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        assert module.revision == "0006_add_chunks_full_text_search"
        assert module.down_revision == "0005_create_evaluation_tables"
        assert hasattr(module, "upgrade")
        assert hasattr(module, "downgrade")

    def test_migration_0006_upgrade_and_downgrade_reversible(self) -> None:
        """Verify migration 0006 upgrade and downgrade execute cleanly on a test engine."""
        test_engine = sa.create_engine("sqlite:///:memory:")
        meta = sa.MetaData()
        sa.Table(
            "chunks",
            meta,
            sa.Column("id", sa.Integer, primary_key=True),
            sa.Column("text", sa.Text, nullable=False),
        )
        meta.create_all(test_engine)

        spec = importlib.util.spec_from_file_location("migration_0006", MIGRATION_0006_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # 1. Upgrade
        with test_engine.begin() as conn:
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                module.upgrade()

        insp = sa.inspect(test_engine)
        cols_after_upgrade = {c["name"] for c in insp.get_columns("chunks")}
        assert "tsv" in cols_after_upgrade

        # 2. Downgrade
        with test_engine.begin() as conn:
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                module.downgrade()

        insp_after = sa.inspect(test_engine)
        cols_after_downgrade = {c["name"] for c in insp_after.get_columns("chunks")}
        assert "tsv" not in cols_after_downgrade

    def test_chunk_model_metadata_includes_tsv(self) -> None:
        """Verify Chunk SQLAlchemy model includes the tsv column with deferred loading."""
        assert "chunks" in Base.metadata.tables
        table = Base.metadata.tables["chunks"]
        assert "tsv" in table.columns
        tsv_col = table.columns["tsv"]
        assert tsv_col.nullable is True


# ==============================================================================
# 2. Lexical Ranking, Queries, and Deterministic Ties Tests
# ==============================================================================


class TestLexicalRetrievalServiceRanking:
    """Tests verifying lexical query matching, ranking, and deterministic ordering."""

    def test_lexical_retrieval_relevance_ranking(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Verify chunk with multiple keyword occurrences scores higher than single occurrence."""
        doc = _create_test_document(db_session, "platform.md", DocumentStatus.READY)

        # Chunk with high frequency of term 'architecture'
        chunk_high = _create_test_chunk(
            db_session,
            doc,
            chunk_index=0,
            text="The architecture of EvidenceDesk is modular. This architecture emphasizes architecture patterns.",
        )
        # Chunk with single mention
        chunk_low = _create_test_chunk(
            db_session,
            doc,
            chunk_index=1,
            text="General overview mentioning architecture once.",
        )
        # Chunk without the term
        _create_test_chunk(
            db_session,
            doc,
            chunk_index=2,
            text="Completely unrelated content about database indexing.",
        )

        response = lexical_service.retrieve("architecture", top_k=5)

        assert isinstance(response, LexicalRetrievalResponse)
        assert response.returned_count == 2
        assert len(response.results) == 2

        # First result should be the high-frequency chunk
        assert response.results[0].chunk_id == chunk_high.id
        assert response.results[0].rank == 1
        assert response.results[1].chunk_id == chunk_low.id
        assert response.results[1].rank == 2
        assert response.results[0].score >= response.results[1].score

    def test_deterministic_tie_breaking(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """When relevance scores tie, ordering must deterministically break ties by doc_id and chunk_index."""
        doc_a = _create_test_document(db_session, "a_manual.md", DocumentStatus.READY)
        doc_b = _create_test_document(db_session, "b_manual.md", DocumentStatus.READY)

        # Ensure doc_a.id < doc_b.id for deterministic test assertion
        if doc_a.id > doc_b.id:
            doc_a, doc_b = doc_b, doc_a

        # Create chunks with identical text (identical relevance score)
        chunk_a0 = _create_test_chunk(db_session, doc_a, chunk_index=0, text="Configuration parameters.")
        chunk_a1 = _create_test_chunk(db_session, doc_a, chunk_index=1, text="Configuration parameters.")
        chunk_b0 = _create_test_chunk(db_session, doc_b, chunk_index=0, text="Configuration parameters.")

        response = lexical_service.retrieve("Configuration", top_k=10)

        assert response.returned_count == 3
        # Tie-break order must be: doc_a chunk 0, doc_a chunk 1, doc_b chunk 0
        assert response.results[0].chunk_id == chunk_a0.id
        assert response.results[1].chunk_id == chunk_a1.id
        assert response.results[2].chunk_id == chunk_b0.id

    def test_ready_document_filtering(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Chunks belonging to non-READY documents must never be returned."""
        ready_doc = _create_test_document(db_session, "ready.md", DocumentStatus.READY)
        processing_doc = _create_test_document(db_session, "processing.md", DocumentStatus.PROCESSING)
        failed_doc = _create_test_document(db_session, "failed.md", DocumentStatus.FAILED)
        uploaded_doc = _create_test_document(db_session, "uploaded.md", DocumentStatus.UPLOADED)

        ready_chunk = _create_test_chunk(db_session, ready_doc, 0, "Security guidelines for EvidenceDesk.")
        _create_test_chunk(db_session, processing_doc, 0, "Security guidelines for EvidenceDesk.")
        _create_test_chunk(db_session, failed_doc, 0, "Security guidelines for EvidenceDesk.")
        _create_test_chunk(db_session, uploaded_doc, 0, "Security guidelines for EvidenceDesk.")

        response = lexical_service.retrieve("Security guidelines", top_k=10)

        assert response.returned_count == 1
        assert response.results[0].chunk_id == ready_chunk.id
        assert response.results[0].document_id == ready_doc.id

    def test_document_id_filtering(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """When document_ids is specified, only chunks from those documents are returned."""
        doc1 = _create_test_document(db_session, "doc1.md", DocumentStatus.READY)
        doc2 = _create_test_document(db_session, "doc2.md", DocumentStatus.READY)

        chunk1 = _create_test_chunk(db_session, doc1, 0, "PostgreSQL performance optimization.")
        _create_test_chunk(db_session, doc2, 0, "PostgreSQL performance optimization.")

        response = lexical_service.retrieve("PostgreSQL", document_ids=[doc1.id])

        assert response.returned_count == 1
        assert response.results[0].chunk_id == chunk1.id

    def test_invalid_document_id_raises_value_error(
        self,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Invalid document UUID string raises ValueError."""
        with pytest.raises(ValueError, match="Invalid document UUID"):
            lexical_service.retrieve("query", document_ids=["not-a-valid-uuid"])


# ==============================================================================
# 3. Robust Query Handling & Syntax Safety Tests
# ==============================================================================


class TestLexicalQueryParsingSafety:
    """Tests ensuring query strings of all varieties execute without database errors."""

    def test_empty_and_whitespace_query_returns_empty_results(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Empty or whitespace-only queries return an empty response with zero DB errors."""
        doc = _create_test_document(db_session, "doc.md", DocumentStatus.READY)
        _create_test_chunk(db_session, doc, 0, "Sample content.")

        res_empty = lexical_service.retrieve("")
        assert res_empty.returned_count == 0
        assert res_empty.results == []

        res_spaces = lexical_service.retrieve("    \t\n  ")
        assert res_spaces.returned_count == 0
        assert res_spaces.results == []

    def test_punctuation_only_query_returns_empty_results(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Queries composed entirely of punctuation return empty results without DB errors."""
        doc = _create_test_document(db_session, "doc.md", DocumentStatus.READY)
        _create_test_chunk(db_session, doc, 0, "Sample content.")

        res_punct = lexical_service.retrieve("??? !!! ... ,,, :; -_")
        assert res_punct.returned_count == 0
        assert res_punct.results == []

    def test_postgresql_syntax_characters_handled_safely(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Queries containing full-text syntax characters (&, |, !, *, :, <>, quotes) execute safely."""
        doc = _create_test_document(db_session, "doc.md", DocumentStatus.READY)
        chunk = _create_test_chunk(db_session, doc, 0, "Architecture survey and design v1.0 specifications.")

        # Test various combinations of PostgreSQL full-text syntax characters
        problematic_queries = [
            "Architecture & Survey",
            "Architecture | Survey",
            "!Survey",
            "Architecture:Survey",
            "Architecture*",
            "(Architecture <-> Survey)",
            "'Architecture' \"Survey\"",
            "& | ! ( ) : *",
        ]

        for q in problematic_queries:
            # Must not throw database error
            res = lexical_service.retrieve(q)
            assert isinstance(res, LexicalRetrievalResponse)

        # The query with searchable keywords must successfully retrieve the matching chunk
        valid_res = lexical_service.retrieve("Architecture & Survey: (v1.0)")
        assert valid_res.returned_count == 1
        assert valid_res.results[0].chunk_id == chunk.id

    def test_empty_result_set_when_no_terms_match(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Query with no matches returns empty response gracefully."""
        doc = _create_test_document(db_session, "doc.md", DocumentStatus.READY)
        _create_test_chunk(db_session, doc, 0, "EvidenceDesk system documentation.")

        res = lexical_service.retrieve("nonexistenttermxyz12345")
        assert res.returned_count == 0
        assert res.results == []

    def test_query_validation_type_and_length(
        self,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Non-string queries and queries exceeding 2,000 characters raise InvalidQueryError."""
        with pytest.raises(InvalidQueryError, match="Query must be a string"):
            lexical_service.retrieve(123)  # type: ignore[arg-type]

        with pytest.raises(InvalidQueryError, match="exceeds maximum permitted limit"):
            lexical_service.retrieve("a" * 2001)


# ==============================================================================
# 4. Parameter Validation, Bounding, and Threshold Tests
# ==============================================================================


class TestLexicalParametersAndThresholds:
    """Tests validating top_k and score_threshold parameter enforcement."""

    def test_top_k_bounding_and_validation(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Enforces top_k range [1, 50] and bounds returned candidates."""
        doc = _create_test_document(db_session, "doc.md", DocumentStatus.READY)
        for i in range(5):
            _create_test_chunk(db_session, doc, i, f"Keyword match iteration {i}.")

        # Valid top_k bounds candidate count
        res = lexical_service.retrieve("Keyword", top_k=2)
        assert res.returned_count == 2
        assert len(res.results) == 2

        # Invalid top_k
        with pytest.raises(InvalidTopKError, match="must be between 1 and 50"):
            lexical_service.retrieve("Keyword", top_k=0)

        with pytest.raises(InvalidTopKError, match="must be between 1 and 50"):
            lexical_service.retrieve("Keyword", top_k=51)

        with pytest.raises(InvalidTopKError, match="must be an integer"):
            lexical_service.retrieve("Keyword", top_k=True)  # bool rejected

        with pytest.raises(InvalidTopKError, match="must be an integer"):
            lexical_service.retrieve("Keyword", top_k="five")  # type: ignore[arg-type]

    def test_score_threshold_filtering(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """Enforces score_threshold filtering and validates parameter bounds."""
        doc = _create_test_document(db_session, "doc.md", DocumentStatus.READY)
        _create_test_chunk(db_session, doc, 0, "Repeated match match match in text.")
        _create_test_chunk(db_session, doc, 1, "Single match in text with many other filler words here.")

        # Both match without threshold
        res_all = lexical_service.retrieve("match", score_threshold=None)
        assert res_all.returned_count == 2

        # Higher threshold filters out the lower-scoring chunk
        res_filtered = lexical_service.retrieve("match", score_threshold=0.3)
        assert res_filtered.returned_count == 1
        assert res_filtered.results[0].score >= 0.3

        # Invalid thresholds
        with pytest.raises(InvalidScoreThresholdError, match="must be a finite number >= 0.0"):
            lexical_service.retrieve("match", score_threshold=-0.1)

        with pytest.raises(InvalidScoreThresholdError, match="must be a float or int"):
            lexical_service.retrieve("match", score_threshold=True)

        with pytest.raises(InvalidScoreThresholdError, match="must be a float or int"):
            lexical_service.retrieve("match", score_threshold="high")  # type: ignore[arg-type]


# ==============================================================================
# 5. Contract Compatibility & Dense-Only Isolation Tests
# ==============================================================================


class TestLexicalContractCompatibility:
    """Tests proving compatibility with existing retrieval contracts and isolation of dense retrieval."""

    def test_lexical_candidate_is_instance_of_retrieved_chunk(
        self,
        db_session: Session,
        lexical_service: LexicalRetrievalService,
    ) -> None:
        """LexicalRetrievedChunk is a subclass instance of RetrievedChunk with clear score semantics."""
        doc = _create_test_document(db_session, "guide.md", DocumentStatus.READY)
        chunk = _create_test_chunk(
            db_session,
            doc,
            0,
            "EvidenceDesk user manual and operating instructions.",
            heading="Section 1",
        )

        res = lexical_service.retrieve("operating instructions")
        assert res.returned_count == 1
        retrieved = res.results[0]

        # Verify contract inheritance
        assert isinstance(retrieved, LexicalRetrievedChunk)
        assert isinstance(retrieved, RetrievedChunk)

        # Verify fields
        assert retrieved.chunk_id == chunk.id
        assert retrieved.document_id == doc.id
        assert retrieved.document_filename == "guide.md"
        assert retrieved.chunk_index == 0
        assert retrieved.text == chunk.text
        assert retrieved.heading == "Section 1"
        assert retrieved.rank == 1

        # Score semantics verification: cosine_distance is None for lexical
        assert retrieved.cosine_distance is None
        assert retrieved.model_id == "postgresql-textsearch"
        assert retrieved.score > 0.0

    def test_production_retrieval_service_remains_dense_only(
        self,
        db_session: Session,
    ) -> None:
        """Verify production RetrievalService continues to use dense-only vector retrieval unchanged."""
        mock_provider = DeterministicMockEmbeddingProvider(model_id="mock-bge-small-384", dimension=384)
        dense_service = RetrievalService(db=db_session, provider=mock_provider)

        doc = _create_test_document(db_session, "dense_doc.md", DocumentStatus.READY)
        chunk = _create_test_chunk(db_session, doc, 0, "Vector semantic search test content.")

        # Add mock embedding
        emb = ChunkEmbedding(
            id=uuid.uuid4(),
            chunk_id=chunk.id,
            document_id=doc.id,
            model_id=mock_provider.model_id,
            dimension=mock_provider.dimension,
            embedding=[0.0] * 383 + [1.0],
        )
        db_session.add(emb)
        db_session.commit()

        # Dense retrieval produces standard RetrievedChunk with cosine_distance and model_id
        dense_res = dense_service.retrieve("search query", top_k=5)
        assert dense_res.model_id == mock_provider.model_id
        assert dense_res.returned_count == 1
        assert dense_res.results[0].cosine_distance is not None
        assert dense_res.results[0].model_id == mock_provider.model_id
