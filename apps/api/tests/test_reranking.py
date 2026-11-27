"""Unit and offline integration tests for Cross-Encoder Reranking (Stage 8.4).

Verifies:
1. RerankerConfig validation (top_n <= max_candidates, bounds on batch_size and candidates).
2. DeterministicMockReranker keyword overlap scoring and score injection.
3. Deterministic 4-tier tie-breaking (reranker_score DESC, initial_rank ASC, document_id ASC, chunk_index ASC).
4. Candidate metadata and citation identity preservation (chunk_id, document_id, text, scores, page numbers, headings).
5. Empty candidate sequence handling (returns [] gracefully without provider invocation).
6. Candidate limit validation (RerankerCandidateLimitError when candidates exceed capacity).
7. Provider-neutral factory behavior (disabled by default, no silent mock fallback, error on invalid provider).
8. Lazy dependency loading and error handling in SentenceTransformersCrossEncoderProvider.
9. RetrievalService integration:
   - Disabled by default (returns base RetrievedChunk/FusedRetrievedChunk).
   - Explicit opt-in (rerank=True) with dense_only, lexical_only, and hybrid_rrf strategies.
   - Rejection of cosine score_threshold when rerank is enabled (InvalidScoreThresholdError).
   - Explicit failure with RerankerDisabledError when rerank is requested without a configured provider.
   - No silent fallback to mock or unranked candidates on provider failure.
10. End-to-end QuestionAnsweringService integration:
    - ContextBuilder formatting with RerankedRetrievedChunk.
    - Grounded citation resolution and provenance.
    - Honest abstention when zero evidence is retrieved.
11. FastAPI HTTP route error mapping (HTTP 400 for RerankerDisabledError and InvalidScoreThresholdError).
"""

from collections.abc import Generator
from datetime import datetime, timezone
import json
import math
import sqlite3
from typing import Any
from unittest.mock import ANY, MagicMock, patch
import uuid

import pytest
from pydantic import ValidationError
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.embeddings.mock import DeterministicMockEmbeddingProvider
from app.generation.context import ContextBuilder
from app.generation.mock import DeterministicMockGenerator
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.reranking import (
    DeterministicMockReranker,
    RerankerCandidateLimitError,
    RerankerConfig,
    RerankerConfigurationError,
    RerankerDisabledError,
    RerankerError,
    RerankerInferenceError,
    SentenceTransformersCrossEncoderProvider,
    apply_score_fusion,
    compute_sigmoid,
    get_reranker_provider,
    sort_reranked_candidates,
)
from app.schemas.qa import QARequest
from app.schemas.retrieval import (
    FusedRetrievedChunk,
    LexicalRetrievedChunk,
    RerankedRetrievedChunk,
    RetrievalStrategy,
    RetrievedChunk,
)
from app.services.exceptions import (
    InvalidQueryError,
    InvalidScoreThresholdError,
    InvalidTopKError,
    RetrievalError,
)
from app.services.lexical import LexicalRetrievalService, register_sqlite_fulltext_functions
from app.services.qa import QuestionAnsweringService
from app.services.retrieval import RetrievalService

# Register sqlite adapter for list so in-memory SQLite tests can handle vector JSON
sqlite3.register_adapter(list, json.dumps)


# ==============================================================================
# Helper Factories & Fixtures
# ==============================================================================


def make_dummy_chunk(
    chunk_index: int = 0,
    text: str = "Evidence passage text",
    score: float = 0.85,
    document_id: uuid.UUID | None = None,
    chunk_id: uuid.UUID | None = None,
    page_number: int | None = 1,
    heading: str | None = "Section 1",
    cosine_distance: float | None = 0.15,
) -> RetrievedChunk:
    """Create a minimal RetrievedChunk for testing."""
    return RetrievedChunk(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        document_filename="test_doc.md",
        chunk_index=chunk_index,
        text=text,
        score=score,
        cosine_distance=cosine_distance,
        page_number=page_number,
        page_numbers=[page_number] if page_number is not None else [],
        heading=heading,
        heading_level=2 if heading else None,
        metadata={"source": "test"},
        model_id="test-embedding-model",
    )


def make_dummy_fused_chunk(
    chunk_index: int = 0,
    text: str = "Fused hybrid passage text",
    rrf_score: float = 0.032,
    dense_score: float | None = 0.82,
    lexical_score: float | None = 0.45,
    dense_rank: int | None = 1,
    lexical_rank: int | None = 2,
    document_id: uuid.UUID | None = None,
    chunk_id: uuid.UUID | None = None,
) -> FusedRetrievedChunk:
    """Create a minimal FusedRetrievedChunk for testing."""
    return FusedRetrievedChunk(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        document_filename="fused_doc.md",
        chunk_index=chunk_index,
        text=text,
        score=rrf_score,
        rrf_score=rrf_score,
        dense_rank=dense_rank,
        lexical_rank=lexical_rank,
        dense_score=dense_score,
        lexical_score=lexical_score,
        cosine_distance=0.18 if dense_score is not None else None,
        page_number=1,
        page_numbers=[1],
        heading="Hybrid Section",
        heading_level=1,
        metadata={"source": "hybrid"},
        model_id="hybrid-rrf",
    )


def make_dummy_lexical_chunk(
    chunk_index: int = 0,
    text: str = "Lexical text search passage",
    score: float = 0.65,
    document_id: uuid.UUID | None = None,
    chunk_id: uuid.UUID | None = None,
) -> LexicalRetrievedChunk:
    """Create a minimal LexicalRetrievedChunk for testing."""
    return LexicalRetrievedChunk(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        document_filename="lexical_doc.md",
        chunk_index=chunk_index,
        text=text,
        score=score,
        rank_score=score,
        cosine_distance=None,
        page_number=2,
        page_numbers=[2],
        heading="Lexical Search",
        heading_level=1,
        metadata={"source": "lexical"},
        model_id="postgres-fts",
    )


@pytest.fixture
def sqlite_engine() -> Generator[sa.Engine, None, None]:
    """Provide an in-memory SQLite engine with full-text functions and cosine distance."""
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
    """Provide a transactional database session for tests."""
    with Session(sqlite_engine) as session:
        yield session


def _seed_sample_corpus(session: Session, embedding_provider: DeterministicMockEmbeddingProvider) -> Document:
    """Seed sample documents and chunks into the test database."""
    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        original_filename="distributed_consensus.md",
        content_type="text/markdown",
        size_bytes=1024,
        sha256="c" * 64,
        storage_key="storage/distributed_consensus.md",
        status=DocumentStatus.READY,
    )
    session.add(doc)
    session.flush()

    passages = [
        "Raft is a consensus algorithm designed as an alternative to Paxos. It achieves consensus via leader election.",
        "In Raft, heartbeats are sent periodically by the leader to prevent follower election timeouts from firing.",
        "Byzantine fault tolerance addresses consensus in arbitrary or adversarial conditions with untrusted participants.",
        "Two-phase locking is a concurrency control method used in traditional relational database transaction engines.",
    ]

    for idx, text in enumerate(passages):
        cid = uuid.uuid4()
        chunk = Chunk(
            id=cid,
            document_id=doc_id,
            chunk_index=idx,
            text=text,
            token_count=len(text.split()),
            character_count=len(text),
            start_char_offset=0,
            end_char_offset=len(text),
            source_format="text/markdown",
            page_number=1,
            page_numbers=[1],
            heading="Consensus Overview",
            heading_level=1,
            metadata_={"doc": "consensus"},
        )
        session.add(chunk)
        session.flush()

        emb_vector = embedding_provider.embed_query(text)
        embedding = ChunkEmbedding(
            chunk_id=cid,
            document_id=doc_id,
            embedding=emb_vector,
            dimension=len(emb_vector),
            model_id=embedding_provider.model_id,
        )
        session.add(embedding)

    session.commit()
    return doc


# ==============================================================================
# Unit Tests: RerankerConfig & Bounds Validation
# ==============================================================================


class TestRerankerConfig:
    """Validate configuration bounds, defaults, and cross-field constraints."""

    def test_default_config_values(self) -> None:
        """Verify standard defaults for reranker configuration."""
        cfg = RerankerConfig()
        assert cfg.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert cfg.top_n == 5
        assert cfg.max_candidates == 50
        assert cfg.batch_size == 16

    def test_custom_valid_config(self) -> None:
        """Verify custom valid configuration parameters."""
        cfg = RerankerConfig(
            model_name="BAAI/bge-reranker-large",
            top_n=10,
            max_candidates=40,
            batch_size=32,
        )
        assert cfg.model_name == "BAAI/bge-reranker-large"
        assert cfg.top_n == 10
        assert cfg.max_candidates == 40
        assert cfg.batch_size == 32

    def test_top_n_exceeds_max_candidates_raises_error(self) -> None:
        """Verify ValueError when top_n > max_candidates."""
        with pytest.raises(ValueError, match="cannot exceed max_candidates"):
            RerankerConfig(top_n=30, max_candidates=20)

    def test_top_n_out_of_bounds_raises_error(self) -> None:
        """Verify validation errors when top_n is < 1 or > 50."""
        with pytest.raises(ValidationError):
            RerankerConfig(top_n=0)

        with pytest.raises(ValidationError):
            RerankerConfig(top_n=51, max_candidates=60)

    def test_batch_size_out_of_bounds_raises_error(self) -> None:
        """Verify validation errors when batch_size is < 1 or > 64."""
        with pytest.raises(ValidationError):
            RerankerConfig(batch_size=0)

        with pytest.raises(ValidationError):
            RerankerConfig(batch_size=65)


# ==============================================================================
# Unit Tests: Deterministic Sorting & Tie-Breaking
# ==============================================================================


class TestRerankerDeterministicSorting:
    """Verify 4-tier deterministic tie-breaking logic."""

    def test_primary_sort_reranker_score_desc(self) -> None:
        """Chunks with higher reranker_score must precede lower scores."""
        doc_id = uuid.uuid4()
        c1 = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=0, text="First", document_id=doc_id).model_dump(),
            reranker_score=0.40,
            reranker_rank=1,
            initial_score=0.85,
            initial_rank=1,
            retrieval_strategy="dense_only",
        )
        c2 = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=1, text="Second", document_id=doc_id).model_dump(),
            reranker_score=0.92,
            reranker_rank=2,
            initial_score=0.80,
            initial_rank=2,
            retrieval_strategy="dense_only",
        )

        sorted_chunks = sort_reranked_candidates([c1, c2])
        assert sorted_chunks[0].chunk_index == 1
        assert sorted_chunks[0].reranker_score == 0.92
        assert sorted_chunks[1].chunk_index == 0
        assert sorted_chunks[1].reranker_score == 0.40

    def test_secondary_sort_initial_rank_asc_on_tied_scores(self) -> None:
        """Chunks with equal reranker_score must break ties using initial_rank ASC."""
        doc_id = uuid.uuid4()
        c1 = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=2, text="Initial Rank 5", document_id=doc_id).model_dump(),
            reranker_score=0.75,
            reranker_rank=1,
            initial_score=0.70,
            initial_rank=5,
            retrieval_strategy="dense_only",
        )
        c2 = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=0, text="Initial Rank 2", document_id=doc_id).model_dump(),
            reranker_score=0.75,
            reranker_rank=2,
            initial_score=0.85,
            initial_rank=2,
            retrieval_strategy="dense_only",
        )

        sorted_chunks = sort_reranked_candidates([c1, c2])
        assert sorted_chunks[0].initial_rank == 2
        assert sorted_chunks[1].initial_rank == 5

    def test_tertiary_sort_document_id_asc_on_tied_initial_rank(self) -> None:
        """Chunks with equal scores and initial ranks break ties by document UUID string ASC."""
        doc_id_low = uuid.UUID("11111111-1111-1111-1111-111111111111")
        doc_id_high = uuid.UUID("99999999-9999-9999-9999-999999999999")

        c_high = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=0, text="High Doc", document_id=doc_id_high).model_dump(),
            reranker_score=0.50,
            reranker_rank=1,
            initial_score=0.80,
            initial_rank=1,
            retrieval_strategy="dense_only",
        )
        c_low = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=0, text="Low Doc", document_id=doc_id_low).model_dump(),
            reranker_score=0.50,
            reranker_rank=2,
            initial_score=0.80,
            initial_rank=1,
            retrieval_strategy="dense_only",
        )

        sorted_chunks = sort_reranked_candidates([c_high, c_low])
        assert sorted_chunks[0].document_id == doc_id_low
        assert sorted_chunks[1].document_id == doc_id_high

    def test_quaternary_sort_chunk_index_asc_on_all_tied(self) -> None:
        """Chunks with identical score, initial rank, and document_id break ties by chunk_index ASC."""
        doc_id = uuid.uuid4()
        c_idx4 = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=4, text="Index 4", document_id=doc_id).model_dump(),
            reranker_score=0.50,
            reranker_rank=1,
            initial_score=0.80,
            initial_rank=1,
            retrieval_strategy="dense_only",
        )
        c_idx1 = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=1, text="Index 1", document_id=doc_id).model_dump(),
            reranker_score=0.50,
            reranker_rank=2,
            initial_score=0.80,
            initial_rank=1,
            retrieval_strategy="dense_only",
        )

        sorted_chunks = sort_reranked_candidates([c_idx4, c_idx1])
        assert sorted_chunks[0].chunk_index == 1
        assert sorted_chunks[1].chunk_index == 4


# ==============================================================================
# Unit Tests: DeterministicMockReranker
# ==============================================================================


class TestDeterministicMockReranker:
    """Verify DeterministicMockReranker functionality and provenance retention."""

    def test_empty_candidates_returns_empty_list(self) -> None:
        """Empty candidate input returns an empty list without error."""
        reranker = DeterministicMockReranker()
        results = reranker.rerank(query="consensus algorithm", candidates=[])
        assert results == []

    def test_exceeding_max_candidates_raises_limit_error(self) -> None:
        """Passing more candidates than max_candidates raises RerankerCandidateLimitError."""
        config = RerankerConfig(max_candidates=5)
        reranker = DeterministicMockReranker(config=config)
        candidates = [make_dummy_chunk(chunk_index=i) for i in range(6)]

        with pytest.raises(RerankerCandidateLimitError, match="exceeds maximum permissible"):
            reranker.rerank(query="query", candidates=candidates)

    def test_score_map_injection(self) -> None:
        """Explicit score_map overrides keyword scoring for specified chunk UUIDs."""
        c1 = make_dummy_chunk(chunk_index=0, text="Unrelated text about cooking", score=0.90)
        c2 = make_dummy_chunk(chunk_index=1, text="Direct match on raft consensus", score=0.80)

        # Force cooking chunk to have highest reranker score
        score_map = {c1.chunk_id: 0.99, c2.chunk_id: 0.10}
        reranker = DeterministicMockReranker(score_map=score_map)

        results = reranker.rerank(query="raft consensus", candidates=[c1, c2])
        assert len(results) == 2
        assert results[0].chunk_id == c1.chunk_id
        assert results[0].reranker_score == 0.99
        assert results[0].reranker_rank == 1
        assert results[1].chunk_id == c2.chunk_id
        assert results[1].reranker_score == 0.10
        assert results[1].reranker_rank == 2

    def test_keyword_overlap_ranking(self) -> None:
        """Passages with higher query keyword overlap rank higher when no score_map is provided."""
        c_low = make_dummy_chunk(chunk_index=0, text="Relational database engines with B-trees", score=0.88)
        c_high = make_dummy_chunk(chunk_index=1, text="Raft leader election ensures distributed consensus", score=0.70)

        reranker = DeterministicMockReranker()
        results = reranker.rerank(query="raft leader election consensus", candidates=[c_low, c_high])

        assert len(results) == 2
        assert results[0].chunk_id == c_high.chunk_id
        assert results[0].reranker_rank == 1
        assert results[1].chunk_id == c_low.chunk_id
        assert results[1].reranker_rank == 2

    def test_provenance_and_metadata_preservation_dense(self) -> None:
        """Verify all dense metadata and provenance fields are preserved after reranking."""
        c = make_dummy_chunk(
            chunk_index=3,
            text="Passage text",
            score=0.87,
            page_number=4,
            heading="Section A",
            cosine_distance=0.13,
        )
        reranker = DeterministicMockReranker()
        results = reranker.rerank(query="passage", candidates=[c])

        item = results[0]
        assert item.chunk_id == c.chunk_id
        assert item.document_id == c.document_id
        assert item.document_filename == c.document_filename
        assert item.chunk_index == 3
        assert item.text == "Passage text"
        assert item.initial_score == 0.87
        assert item.initial_rank == 1
        assert item.retrieval_strategy == "dense_only"
        assert item.dense_score == 0.87
        assert item.lexical_score is None
        assert item.rrf_score is None
        assert item.cosine_distance == 0.13
        assert item.page_number == 4
        assert item.heading == "Section A"
        assert item.model_id == reranker.model_id

    def test_provenance_and_metadata_preservation_hybrid(self) -> None:
        """Verify hybrid RRF provenance (dense_score, lexical_score, rrf_score) is preserved."""
        c = make_dummy_fused_chunk(
            chunk_index=2,
            text="Hybrid text",
            rrf_score=0.033,
            dense_score=0.78,
            lexical_score=0.55,
        )
        reranker = DeterministicMockReranker()
        results = reranker.rerank(query="hybrid", candidates=[c])

        item = results[0]
        assert item.retrieval_strategy == "hybrid_rrf"
        assert item.initial_score == 0.033
        assert item.rrf_score == 0.033
        assert item.dense_score == 0.78
        assert item.lexical_score == 0.55
        assert item.cosine_distance == 0.18

    def test_provenance_and_metadata_preservation_lexical(self) -> None:
        """Verify lexical provenance (lexical_score) is preserved."""
        c = make_dummy_lexical_chunk(chunk_index=1, text="Lexical search match", score=0.62)
        reranker = DeterministicMockReranker()
        results = reranker.rerank(query="lexical match", candidates=[c])

        item = results[0]
        assert item.retrieval_strategy == "lexical_only"
        assert item.initial_score == 0.62
        assert item.lexical_score == 0.62
        assert item.dense_score is None
        assert item.rrf_score is None
        assert item.cosine_distance is None

    def test_top_n_truncation(self) -> None:
        """Verify that output candidate list is truncated to specified top_n."""
        candidates = [make_dummy_chunk(chunk_index=i, text=f"Chunk {i}") for i in range(10)]
        reranker = DeterministicMockReranker(config=RerankerConfig(top_n=3))

        results = reranker.rerank(query="Chunk", candidates=candidates, top_n=3)
        assert len(results) == 3
        assert [r.reranker_rank for r in results] == [1, 2, 3]


# ==============================================================================
# Unit Tests: CrossEncoder Provider & Factory Isolation
# ==============================================================================


class TestCrossEncoderProviderAndFactory:
    """Verify sentence-transformers wrapper isolation and factory defaults."""

    def test_factory_returns_none_by_default(self) -> None:
        """get_reranker_provider returns None when RERANKER_PROVIDER='none'."""
        settings = Settings(RERANKER_PROVIDER="none", RERANKER_ENABLED=False)
        provider = get_reranker_provider(settings)
        assert provider is None

    def test_factory_returns_mock_when_configured(self) -> None:
        """get_reranker_provider returns DeterministicMockReranker when configured."""
        settings = Settings(RERANKER_PROVIDER="mock")
        provider = get_reranker_provider(settings)
        assert isinstance(provider, DeterministicMockReranker)
        assert provider.model_id == "mock-reranker-v1"

    def test_factory_raises_configuration_error_on_invalid_provider(self) -> None:
        """get_reranker_provider raises RerankerConfigurationError for unsupported providers."""
        settings = Settings(RERANKER_PROVIDER="cohere_rerank")
        with pytest.raises(RerankerConfigurationError, match="Unsupported RERANKER_PROVIDER"):
            get_reranker_provider(settings)

    def test_cross_encoder_missing_package_raises_configuration_error(self) -> None:
        """When sentence_transformers is unavailable, loading raises RerankerConfigurationError."""
        provider = SentenceTransformersCrossEncoderProvider(model_name="mock-model")

        with patch.dict("sys.modules", {"sentence_transformers": None}):
            with pytest.raises(RerankerConfigurationError, match="sentence_transformers package is required"):
                provider._load_model()

    def test_cross_encoder_inference_failure_raises_reranker_inference_error(self) -> None:
        """When model.predict throws an exception, RerankerInferenceError is raised."""
        provider = SentenceTransformersCrossEncoderProvider(model_name="test-model")
        mock_model = MagicMock()
        mock_model.predict.side_effect = RuntimeError("CUDA out of memory")
        provider._model = mock_model

        c = make_dummy_chunk(chunk_index=0, text="Passage text")
        with pytest.raises(RerankerInferenceError, match="Cross-encoder inference failed"):
            provider.rerank(query="query", candidates=[c])


# ==============================================================================
# Integration Tests: RetrievalService with Reranking
# ==============================================================================


class TestRetrievalServiceReranking:
    """Verify RetrievalService routing, fallback prevention, and strategy integration."""

    @pytest.fixture
    def mock_embedder(self) -> DeterministicMockEmbeddingProvider:
        return DeterministicMockEmbeddingProvider(dimension=384)

    @pytest.fixture
    def mock_reranker(self) -> DeterministicMockReranker:
        return DeterministicMockReranker(model_id="mock-reranker-test")

    def test_disabled_by_default(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
        mock_reranker: DeterministicMockReranker,
    ) -> None:
        """RetrievalService does not run reranking by default."""
        _seed_sample_corpus(db_session, mock_embedder)
        service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=mock_reranker,
            settings=Settings(RERANKER_ENABLED=False),
        )

        resp = service.retrieve(query="consensus algorithm", top_k=2)
        assert resp.returned_count == 2
        # Default dense chunks are RetrievedChunk, not RerankedRetrievedChunk
        assert type(resp.results[0]) is RetrievedChunk
        assert not hasattr(resp.results[0], "reranker_score")

    def test_explicit_opt_in_with_dense_strategy(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
        mock_reranker: DeterministicMockReranker,
    ) -> None:
        """Explicit rerank=True reranks dense candidates into RerankedRetrievedChunk."""
        _seed_sample_corpus(db_session, mock_embedder)
        service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=mock_reranker,
            settings=Settings(RERANKER_ENABLED=False),
        )

        resp = service.retrieve(query="raft consensus leader election", top_k=2, rerank=True)
        assert resp.returned_count == 2
        assert resp.model_id == mock_reranker.model_id

        first = resp.results[0]
        assert isinstance(first, RerankedRetrievedChunk)
        assert first.retrieval_strategy == "dense_only"
        assert first.reranker_rank == 1
        assert first.dense_score is not None
        assert first.reranker_score is not None

    def test_explicit_opt_in_with_lexical_strategy(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
        mock_reranker: DeterministicMockReranker,
    ) -> None:
        """Explicit rerank=True reranks lexical candidates into RerankedRetrievedChunk."""
        _seed_sample_corpus(db_session, mock_embedder)
        service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=mock_reranker,
            strategy=RetrievalStrategy.LEXICAL_ONLY,
        )

        resp = service.retrieve(query="Byzantine fault tolerance", top_k=2, rerank=True)
        assert resp.returned_count > 0
        first = resp.results[0]
        assert isinstance(first, RerankedRetrievedChunk)
        assert first.retrieval_strategy == "lexical_only"
        assert first.lexical_score is not None
        assert first.reranker_score is not None

    def test_explicit_opt_in_with_hybrid_strategy(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
        mock_reranker: DeterministicMockReranker,
    ) -> None:
        """Explicit rerank=True reranks hybrid RRF candidates into RerankedRetrievedChunk."""
        _seed_sample_corpus(db_session, mock_embedder)
        service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=mock_reranker,
            strategy=RetrievalStrategy.HYBRID_RRF,
        )

        resp = service.retrieve(query="heartbeats periodic timeouts", top_k=2, rerank=True)
        assert resp.returned_count > 0
        first = resp.results[0]
        assert isinstance(first, RerankedRetrievedChunk)
        assert first.retrieval_strategy == "hybrid_rrf"
        assert first.rrf_score is not None
        assert first.reranker_score is not None

    def test_rejection_of_score_threshold_when_rerank_is_enabled(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
        mock_reranker: DeterministicMockReranker,
    ) -> None:
        """Supplying score_threshold when rerank=True raises InvalidScoreThresholdError."""
        service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=mock_reranker,
        )

        with pytest.raises(InvalidScoreThresholdError, match="cannot be applied when reranking is enabled"):
            service.retrieve(
                query="consensus",
                top_k=2,
                score_threshold=0.5,
                rerank=True,
            )

    def test_rerank_requested_without_provider_raises_reranker_disabled_error(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
    ) -> None:
        """When rerank=True but reranker provider is 'none', raises RerankerDisabledError."""
        service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=None,
            settings=Settings(RERANKER_PROVIDER="none", RERANKER_ENABLED=False),
        )

        with pytest.raises(RerankerDisabledError, match="no reranker provider is configured"):
            service.retrieve(query="consensus", top_k=2, rerank=True)

    def test_empty_retrieval_returns_empty_response_without_reranker_call(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
    ) -> None:
        """When base retrieval returns no candidates, returns empty response without error."""
        # Empty database
        mock_reranker = MagicMock(spec=DeterministicMockReranker)
        mock_reranker.model_id = "mock-reranker"
        service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=mock_reranker,
        )

        resp = service.retrieve(query="nonexistent query", top_k=2, rerank=True)
        assert resp.returned_count == 0
        assert resp.results == []
        mock_reranker.rerank.assert_not_called()

    def test_provider_error_does_not_silently_fallback(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
    ) -> None:
        """Reranker provider error must raise and not silently fall back to unranked candidates."""
        _seed_sample_corpus(db_session, mock_embedder)
        broken_reranker = MagicMock(spec=DeterministicMockReranker)
        broken_reranker.model_id = "broken-reranker"
        broken_reranker.rerank.side_effect = RerankerInferenceError("Device lost connection")

        service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=broken_reranker,
        )

        with pytest.raises(RerankerInferenceError, match="Device lost connection"):
            service.retrieve(query="consensus", top_k=2, rerank=True)

    def test_invalid_query_and_top_k_validation_with_rerank(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
        mock_reranker: DeterministicMockReranker,
    ) -> None:
        """Invalid query strings and out-of-bounds top_k raise errors immediately."""
        service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=mock_reranker,
        )

        with pytest.raises(InvalidQueryError):
            service.retrieve(query="   ", top_k=5, rerank=True)

        with pytest.raises(InvalidTopKError):
            service.retrieve(query="valid query", top_k=0, rerank=True)

        with pytest.raises(InvalidTopKError):
            service.retrieve(query="valid query", top_k=51, rerank=True)


# ==============================================================================
# Integration Tests: QuestionAnsweringService & ContextBuilder with Reranking
# ==============================================================================


class TestQuestionAnsweringWithReranking:
    """Verify ContextBuilder, citations, and abstention with RerankedRetrievedChunk."""

    @pytest.fixture
    def mock_embedder(self) -> DeterministicMockEmbeddingProvider:
        return DeterministicMockEmbeddingProvider(dimension=384)

    @pytest.fixture
    def mock_reranker(self) -> DeterministicMockReranker:
        return DeterministicMockReranker(model_id="mock-reranker-qa")

    def test_context_builder_accepts_reranked_chunks(self) -> None:
        """ContextBuilder correctly formats passages from RerankedRetrievedChunk instances."""
        c1 = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=0, text="First reranked evidence.", page_number=3).model_dump(),
            reranker_score=0.95,
            reranker_rank=1,
            initial_score=0.80,
            initial_rank=2,
            retrieval_strategy="dense_only",
        )
        c2 = RerankedRetrievedChunk(
            **make_dummy_chunk(chunk_index=1, text="Second reranked evidence.", page_number=5).model_dump(),
            reranker_score=0.72,
            reranker_rank=2,
            initial_score=0.88,
            initial_rank=1,
            retrieval_strategy="dense_only",
        )

        builder = ContextBuilder()
        ctx = builder.build_context([c1, c2])

        assert "[1]" in ctx.formatted_context
        assert "[2]" in ctx.formatted_context
        assert "First reranked evidence." in ctx.formatted_context
        assert "Second reranked evidence." in ctx.formatted_context
        assert ctx.marker_map["1"].chunk_id == c1.chunk_id
        assert ctx.marker_map["2"].chunk_id == c2.chunk_id

    def test_qa_service_end_to_end_with_reranking(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
        mock_reranker: DeterministicMockReranker,
    ) -> None:
        """QuestionAnsweringService answers question using reranked evidence citations."""
        _seed_sample_corpus(db_session, mock_embedder)

        retrieval_service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=mock_reranker,
        )
        generator = DeterministicMockGenerator()
        qa_service = QuestionAnsweringService(
            retrieval_service=retrieval_service,
            generation_provider=generator,
        )

        response = qa_service.answer_question(
            query="How does Raft achieve consensus?",
            top_k=2,
            rerank=True,
        )

        assert not response.is_abstained
        assert len(response.citations) >= 1
        citation = response.citations[0]
        assert citation.marker == "[1]"
        assert citation.marker_id == "1"
        assert citation.document_id is not None
        assert citation.chunk_id is not None
        assert len(citation.text) > 0

    def test_qa_service_abstains_honestly_when_no_evidence_with_rerank(
        self,
        db_session: Session,
        mock_embedder: DeterministicMockEmbeddingProvider,
        mock_reranker: DeterministicMockReranker,
    ) -> None:
        """QA service abstains when retrieval with reranking returns zero candidates."""
        # Empty database
        retrieval_service = RetrievalService(
            db=db_session,
            provider=mock_embedder,
            reranker=mock_reranker,
        )
        qa_service = QuestionAnsweringService(
            retrieval_service=retrieval_service,
            generation_provider=DeterministicMockGenerator(),
        )

        response = qa_service.answer_question(
            query="What is the leader election timeout?",
            top_k=2,
            rerank=True,
        )

        assert response.is_abstained is True
        assert response.abstention_reason == "no_evidence_found"
        assert response.citations == []


# ==============================================================================
# Route Tests: FastAPI /qa/answer Reranking Integration
# ==============================================================================


class TestQARoutesReranking:
    """Verify HTTP endpoint behavior for reranking requests and exception mappings."""

    def test_qa_route_rerank_opt_in_success(self, client: Any) -> None:
        """POST /qa/answer forwards rerank=True to service and returns HTTP 200."""
        from app.api.deps import get_qa_service
        from app.schemas.qa import QAResponse

        mock_qa = MagicMock(spec=QuestionAnsweringService)
        mock_qa.answer_question.return_value = QAResponse(
            query="consensus",
            answer="Raft achieves consensus [1].",
            has_citations=False,
            is_valid_citations=True,
            citations=[],
            unsupported_citations=[],
            is_abstained=False,
            abstention_reason=None,
            model_id="mock-gen",
            retrieval_model_id="mock-reranker",
            retrieved_count=1,
        )

        client.app.dependency_overrides[get_qa_service] = lambda: mock_qa
        try:
            resp = client.post(
                "/qa/answer",
                json={"query": "consensus", "top_k": 2, "rerank": True},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["answer"] == "Raft achieves consensus [1]."
            mock_qa.answer_question.assert_called_once_with(
                query="consensus",
                top_k=2,
                document_ids=None,
                score_threshold=None,
                strategy=None,
                rerank=True,
                workspace_id=ANY,
            )
        finally:
            client.app.dependency_overrides.pop(get_qa_service, None)

    def test_qa_route_rerank_with_score_threshold_returns_http_400(self, client: Any) -> None:
        """POST /qa/answer with score_threshold and rerank=True returns HTTP 400."""
        from app.api.deps import get_qa_service

        mock_qa = MagicMock(spec=QuestionAnsweringService)
        mock_qa.answer_question.side_effect = InvalidScoreThresholdError(
            "score_threshold is a cosine similarity threshold and cannot be applied when reranking is enabled."
        )

        client.app.dependency_overrides[get_qa_service] = lambda: mock_qa
        try:
            resp = client.post(
                "/qa/answer",
                json={"query": "consensus", "score_threshold": 0.5, "rerank": True},
            )
            assert resp.status_code == 400
            assert "cannot be applied when reranking is enabled" in resp.json()["detail"]
        finally:
            client.app.dependency_overrides.pop(get_qa_service, None)

    def test_qa_route_rerank_disabled_provider_returns_http_400(self, client: Any) -> None:
        """POST /qa/answer when reranker is disabled returns HTTP 400 with clear message."""
        from app.api.deps import get_qa_service

        mock_qa = MagicMock(spec=QuestionAnsweringService)
        mock_qa.answer_question.side_effect = RerankerDisabledError(
            "Reranking was requested, but no reranker provider is configured (RERANKER_PROVIDER='none')."
        )

        client.app.dependency_overrides[get_qa_service] = lambda: mock_qa
        try:
            resp = client.post(
                "/qa/answer",
                json={"query": "consensus", "rerank": True},
            )
            assert resp.status_code == 400
            assert "no reranker provider is configured" in resp.json()["detail"]
        finally:
            client.app.dependency_overrides.pop(get_qa_service, None)


# ==============================================================================
# Stage 8.5D Phase 4B: Score Fusion Unit Tests
# ==============================================================================


def make_dummy_reranked_chunk(
    chunk_index: int = 0,
    text: str = "text",
    reranker_score: float = 0.0,
    rrf_score: float | None = 0.02,
    initial_score: float = 0.02,
    initial_rank: int = 1,
    document_id: uuid.UUID | None = None,
    document_filename: str = "doc.md",
    model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> RerankedRetrievedChunk:
    """Create a minimal RerankedRetrievedChunk for testing."""
    return RerankedRetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        document_filename=document_filename,
        chunk_index=chunk_index,
        text=text,
        score=reranker_score,
        reranker_score=reranker_score,
        reranker_rank=initial_rank,
        initial_score=initial_score,
        initial_rank=initial_rank,
        retrieval_strategy="hybrid_rrf",
        rrf_score=rrf_score,
        model_id=model_id,
    )


class TestScoreFusion:
    """Comprehensive unit tests for Hybrid RRF + Cross-Encoder Score Fusion."""

    def test_alpha_validation_bounds(self) -> None:
        """Validate that fusion_alpha must be strictly within [0.0, 1.0]."""
        # RerankerConfig validation
        with pytest.raises(ValidationError):
            RerankerConfig(fusion_alpha=-0.1)

        with pytest.raises(ValidationError):
            RerankerConfig(fusion_alpha=1.05)

        # Valid bounds
        cfg_0 = RerankerConfig(fusion_alpha=0.0)
        assert cfg_0.fusion_alpha == 0.0
        cfg_1 = RerankerConfig(fusion_alpha=1.0)
        assert cfg_1.fusion_alpha == 1.0
        cfg_mid = RerankerConfig(fusion_alpha=0.35)
        assert cfg_mid.fusion_alpha == 0.35

        # Function-level validation in apply_score_fusion
        cand = make_dummy_reranked_chunk(reranker_score=0.5, rrf_score=0.02)

        with pytest.raises(ValueError, match="fusion_alpha must be between 0.0 and 1.0"):
            apply_score_fusion([cand], alpha=-0.01)

        with pytest.raises(ValueError, match="fusion_alpha must be between 0.0 and 1.0"):
            apply_score_fusion([cand], alpha=1.01)

    def test_alpha_zero_equivalent_to_rrf_ordering(self) -> None:
        """When alpha=0.0, fused score is 100% normalized RRF, matching RRF ranking."""
        c1 = make_dummy_reranked_chunk(
            document_filename="c1.md",
            chunk_index=0,
            text="chunk 1",
            reranker_score=-10.0,  # CE strongly dislikes c1
            initial_score=0.03,
            rrf_score=0.03,
            initial_rank=1,
        )
        c2 = make_dummy_reranked_chunk(
            document_filename="c2.md",
            chunk_index=1,
            text="chunk 2",
            reranker_score=0.0,
            initial_score=0.02,
            rrf_score=0.02,
            initial_rank=2,
        )
        c3 = make_dummy_reranked_chunk(
            document_filename="c3.md",
            chunk_index=2,
            text="chunk 3",
            reranker_score=10.0,  # CE strongly prefers c3
            initial_score=0.01,
            rrf_score=0.01,
            initial_rank=3,
        )

        sorted_items = sort_reranked_candidates([c1, c2, c3], fusion_alpha=0.0)
        # RRF order must be strictly preserved: c1 (norm 1.0) > c2 (norm 0.5) > c3 (norm 0.0)
        assert [c.document_filename for c in sorted_items] == ["c1.md", "c2.md", "c3.md"]
        assert sorted_items[0].fused_score == pytest.approx(1.0)
        assert sorted_items[1].fused_score == pytest.approx(0.5)
        assert sorted_items[2].fused_score == pytest.approx(0.0)

    def test_alpha_one_equivalent_to_sigmoid_ce_ordering(self) -> None:
        """When alpha=1.0, fused score is 100% sigmoid cross-encoder logit, matching CE ranking."""
        c1 = make_dummy_reranked_chunk(
            document_filename="c1.md",
            chunk_index=0,
            text="chunk 1",
            reranker_score=-10.0,  # CE strongly dislikes c1
            initial_score=0.03,
            rrf_score=0.03,
            initial_rank=1,
        )
        c2 = make_dummy_reranked_chunk(
            document_filename="c2.md",
            chunk_index=1,
            text="chunk 2",
            reranker_score=0.0,
            initial_score=0.02,
            rrf_score=0.02,
            initial_rank=2,
        )
        c3 = make_dummy_reranked_chunk(
            document_filename="c3.md",
            chunk_index=2,
            text="chunk 3",
            reranker_score=10.0,  # CE strongly prefers c3
            initial_score=0.01,
            rrf_score=0.01,
            initial_rank=3,
        )

        sorted_items = sort_reranked_candidates([c1, c2, c3], fusion_alpha=1.0)
        # CE logit order must be strictly preserved: c3 (10.0) > c2 (0.0) > c1 (-10.0)
        assert [c.document_filename for c in sorted_items] == ["c3.md", "c2.md", "c1.md"]
        assert sorted_items[0].fused_score == pytest.approx(compute_sigmoid(10.0))
        assert sorted_items[1].fused_score == pytest.approx(0.5)
        assert sorted_items[2].fused_score == pytest.approx(compute_sigmoid(-10.0))

    def test_alpha_experiments_25_35_50(self) -> None:
        """Verify explicit score calculations for alpha=0.25, 0.35, and 0.50."""
        cA = make_dummy_reranked_chunk(
            document_filename="cA.md",
            chunk_index=0,
            text="Candidate A",
            reranker_score=-1.0,
            initial_score=0.03,
            rrf_score=0.03,
            initial_rank=1,
        )
        cB = make_dummy_reranked_chunk(
            document_filename="cB.md",
            chunk_index=1,
            text="Candidate B",
            reranker_score=3.0,
            initial_score=0.01,
            rrf_score=0.01,
            initial_rank=2,
        )

        norm_rrf_A = 1.0
        norm_rrf_B = 0.0
        ce_sig_A = compute_sigmoid(-1.0)  # ~0.268941
        ce_sig_B = compute_sigmoid(3.0)   # ~0.952574

        for alpha in [0.25, 0.35, 0.50]:
            fused = apply_score_fusion([cA, cB], alpha=alpha)
            expected_A = (1.0 - alpha) * norm_rrf_A + alpha * ce_sig_A
            expected_B = (1.0 - alpha) * norm_rrf_B + alpha * ce_sig_B

            assert fused[0].fused_score == pytest.approx(expected_A)
            assert fused[0].fusion_alpha == alpha
            assert fused[0].score == pytest.approx(expected_A)
            assert fused[0].reranker_score == -1.0
            assert fused[0].rrf_score == 0.03

            assert fused[1].fused_score == pytest.approx(expected_B)
            assert fused[1].fusion_alpha == alpha
            assert fused[1].score == pytest.approx(expected_B)
            assert fused[1].reranker_score == 3.0
            assert fused[1].rrf_score == 0.01

            # Check ranking threshold behavior
            sorted_res = sort_reranked_candidates([cA, cB], fusion_alpha=alpha)
            if expected_A >= expected_B:
                assert sorted_res[0].document_filename == "cA.md"
            else:
                assert sorted_res[0].document_filename == "cB.md"

    def test_single_candidate_pool(self) -> None:
        """Single candidate pool uses norm RRF 1.0."""
        c = make_dummy_reranked_chunk(
            document_filename="single.md",
            chunk_index=0,
            text="Sole candidate",
            reranker_score=2.5,
            initial_score=0.025,
            rrf_score=0.025,
            initial_rank=1,
        )

        fused = apply_score_fusion([c], alpha=0.35)
        assert len(fused) == 1
        expected = (1.0 - 0.35) * 1.0 + 0.35 * compute_sigmoid(2.5)
        assert fused[0].fused_score == pytest.approx(expected)
        assert fused[0].fusion_alpha == 0.35

    def test_equal_rrf_scores_fallback(self) -> None:
        """When max RRF equals min RRF across multiple candidates, use 1.0 for all."""
        c1 = make_dummy_reranked_chunk(
            document_filename="eq1.md",
            chunk_index=0,
            text="Candidate 1",
            reranker_score=1.5,
            initial_score=0.02,
            rrf_score=0.02,
            initial_rank=1,
        )
        c2 = make_dummy_reranked_chunk(
            document_filename="eq2.md",
            chunk_index=1,
            text="Candidate 2",
            reranker_score=4.0,
            initial_score=0.02,
            rrf_score=0.02,
            initial_rank=2,
        )

        fused = apply_score_fusion([c1, c2], alpha=0.5)
        # Both get norm RRF 1.0
        exp_c1 = 0.5 * 1.0 + 0.5 * compute_sigmoid(1.5)
        exp_c2 = 0.5 * 1.0 + 0.5 * compute_sigmoid(4.0)

        assert fused[0].fused_score == pytest.approx(exp_c1)
        assert fused[1].fused_score == pytest.approx(exp_c2)

        # In sorting, eq2 wins because CE logit was higher
        sorted_res = sort_reranked_candidates([c1, c2], fusion_alpha=0.5)
        assert sorted_res[0].document_filename == "eq2.md"

    def test_empty_candidate_pools(self) -> None:
        """Empty candidate pool returns [] safely."""
        assert apply_score_fusion([], alpha=0.35) == []
        assert sort_reranked_candidates([], fusion_alpha=0.35) == []

        mock_reranker = DeterministicMockReranker()
        assert mock_reranker.rerank("query", [], fusion_alpha=0.35) == []

    def test_extreme_logits_and_numerical_stability(self) -> None:
        """Numerically stable sigmoid handles extreme logits without overflow."""
        assert compute_sigmoid(1000.0) == 1.0
        assert compute_sigmoid(-1000.0) == 0.0
        assert compute_sigmoid(0.0) == 0.5
        assert compute_sigmoid(100.0) == pytest.approx(1.0, abs=1e-12)
        assert compute_sigmoid(-100.0) == pytest.approx(0.0, abs=1e-12)

        c_ext_pos = make_dummy_reranked_chunk(
            document_filename="pos.md",
            chunk_index=0,
            text="extreme positive",
            reranker_score=1000.0,
            initial_score=0.02,
            rrf_score=0.02,
            initial_rank=1,
        )
        c_ext_neg = make_dummy_reranked_chunk(
            document_filename="neg.md",
            chunk_index=1,
            text="extreme negative",
            reranker_score=-1000.0,
            initial_score=0.01,
            rrf_score=0.01,
            initial_rank=2,
        )

        fused = apply_score_fusion([c_ext_pos, c_ext_neg], alpha=0.5)
        assert math.isfinite(fused[0].fused_score)
        assert math.isfinite(fused[1].fused_score)
        # pos has norm_rrf=1.0 and sigmoid=1.0 -> fused=1.0
        assert fused[0].fused_score == pytest.approx(1.0)
        # neg has norm_rrf=0.0 and sigmoid=0.0 -> fused=0.0
        assert fused[1].fused_score == pytest.approx(0.0)

    def test_deterministic_tie_breaking_with_fusion(self) -> None:
        """Fused score tie-breaking: fused_score DESC, initial_rank ASC, doc_id ASC, chunk_index ASC."""
        doc_a = uuid.UUID("11111111-1111-1111-1111-111111111111")
        doc_b = uuid.UUID("22222222-2222-2222-2222-222222222222")

        # Two chunks with identical fused score and identical initial rank
        c_b = make_dummy_reranked_chunk(
            document_id=doc_b,
            document_filename="doc_b.md",
            chunk_index=0,
            text="text b",
            reranker_score=0.0,
            initial_score=0.02,
            rrf_score=0.02,
            initial_rank=1,
        )
        c_a = make_dummy_reranked_chunk(
            document_id=doc_a,
            document_filename="doc_a.md",
            chunk_index=0,
            text="text a",
            reranker_score=0.0,
            initial_score=0.02,
            rrf_score=0.02,
            initial_rank=1,
        )

        sorted_res = sort_reranked_candidates([c_b, c_a], fusion_alpha=0.35)
        # doc_a < doc_b alphabetically
        assert sorted_res[0].document_id == doc_a
        assert sorted_res[1].document_id == doc_b

        # If doc_id is also identical, chunk_index breaks tie
        c_chunk2 = c_a.model_copy(update={"chunk_index": 2})
        c_chunk1 = c_a.model_copy(update={"chunk_index": 1})
        sorted_chunks = sort_reranked_candidates([c_chunk2, c_chunk1], fusion_alpha=0.35)
        assert sorted_chunks[0].chunk_index == 1
        assert sorted_chunks[1].chunk_index == 2

    def test_backwards_compatibility_when_fusion_alpha_none(self) -> None:
        """When fusion_alpha is None, sorting preserves legacy behavior (pure reranker_score DESC)."""
        c1 = make_dummy_reranked_chunk(
            document_filename="low_rrf_high_ce.md",
            chunk_index=0,
            text="text",
            reranker_score=5.0,
            initial_score=0.01,
            rrf_score=0.01,
            initial_rank=2,
        )
        c2 = make_dummy_reranked_chunk(
            document_filename="high_rrf_low_ce.md",
            chunk_index=1,
            text="text",
            reranker_score=1.0,
            initial_score=0.05,
            rrf_score=0.05,
            initial_rank=1,
        )

        sorted_res = sort_reranked_candidates([c2, c1], fusion_alpha=None)
        assert sorted_res[0].document_filename == "low_rrf_high_ce.md"
        assert sorted_res[0].fused_score is None
        assert sorted_res[0].fusion_alpha is None
        assert sorted_res[0].score == 5.0

    def test_mock_reranker_fusion_alpha(self) -> None:
        """DeterministicMockReranker respects fusion_alpha configuration and override."""
        c1 = make_dummy_fused_chunk(chunk_index=0, text="first passage", rrf_score=0.03)
        c2 = make_dummy_fused_chunk(chunk_index=1, text="second passage", rrf_score=0.01)

        mock = DeterministicMockReranker(config=RerankerConfig(fusion_alpha=0.25))
        res = mock.rerank("passage", [c1, c2])
        assert len(res) == 2
        assert res[0].fusion_alpha == 0.25
        assert res[0].fused_score is not None

        # Override via parameter
        res_override = mock.rerank("passage", [c1, c2], fusion_alpha=0.50)
        assert res_override[0].fusion_alpha == 0.50

    def test_retrieval_service_fusion_alpha(self, db_session: Session) -> None:
        """RetrievalService forwards fusion_alpha to reranker correctly."""
        mock_reranker = DeterministicMockReranker(config=RerankerConfig(fusion_alpha=0.35))
        service = RetrievalService(
            db=db_session,
            provider=DeterministicMockEmbeddingProvider(),
            reranker=mock_reranker,
            reranker_enabled=True,
        )

        # Invalid fusion_alpha raises ValueError
        with pytest.raises(ValueError, match="fusion_alpha must be a float between 0.0 and 1.0"):
            service.retrieve(query="test", rerank=True, fusion_alpha=-0.5)

        with pytest.raises(ValueError, match="fusion_alpha must be a float between 0.0 and 1.0"):
            service.retrieve(query="test", rerank=True, fusion_alpha=1.5)

