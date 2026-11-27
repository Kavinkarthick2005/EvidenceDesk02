"""Unit and integration tests for Hybrid Retrieval with Reciprocal Rank Fusion (Stage 8.3).

Verifies:
1. RRFConfig validation (smoothing constant k > 0, weights >= 0, at least one positive weight).
2. Exact RRF score calculations using rank positions.
3. Stable candidate deduplication by UUID across dense and lexical rankings.
4. Candidates appearing in only one ranking (dense-only or lexical-only).
5. Empty candidate lists (empty dense, empty lexical, or both empty).
6. Deterministic tie-breaking (rrf_score DESC, document_id ASC, chunk_index ASC).
7. Complete metadata and citation field preservation.
8. Configurable dense and lexical branch weights.
9. Top-k candidate truncation.
10. Strategy selection in RetrievalService ('dense_only', 'lexical_only', 'hybrid_rrf').
11. Preserving dense-only as the default strategy.
12. Strict compatibility boundary: rejection of cosine score_threshold on hybrid and lexical strategies.
13. ContextBuilder compatibility with FusedRetrievedChunk and LexicalRetrievedChunk.
14. QuestionAnsweringService end-to-end integration with hybrid and lexical retrieval strategies.
15. Honest abstention on zero evidence during hybrid retrieval.
"""

from collections.abc import Generator
from datetime import datetime, timezone
import json
import math
import sqlite3
from typing import Any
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
from app.schemas.retrieval import (
    FusedRetrievedChunk,
    LexicalRetrievedChunk,
    RRFConfig,
    RetrievalResponse,
    RetrievalStrategy,
    RetrievedChunk,
)
from app.services.exceptions import (
    InvalidQueryError,
    InvalidScoreThresholdError,
    InvalidTopKError,
)
from app.services.fusion import reciprocal_rank_fusion
from app.services.lexical import LexicalRetrievalService, register_sqlite_fulltext_functions
from app.services.qa import QuestionAnsweringService
from app.services.retrieval import RetrievalService

# Register sqlite adapter for list so in-memory SQLite tests can handle vector JSON
sqlite3.register_adapter(list, json.dumps)


# ==============================================================================
# Database Fixtures
# ==============================================================================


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
    """Provide a scoped session bound to the in-memory SQLite engine."""
    with Session(sqlite_engine) as session:
        yield session


def _create_candidate_chunk(
    chunk_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    filename: str = "test_doc.md",
    chunk_index: int = 0,
    text: str = "Sample chunk content for testing.",
    score: float = 0.85,
    cosine_distance: float | None = 0.15,
    model_id: str = "mock-embedder-v1",
) -> RetrievedChunk:
    """Helper to construct a mock RetrievedChunk."""
    return RetrievedChunk(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        document_filename=filename,
        chunk_index=chunk_index,
        text=text,
        score=score,
        cosine_distance=cosine_distance,
        page_number=1,
        page_numbers=[1],
        heading="Introduction",
        heading_level=1,
        metadata={"section": "intro"},
        model_id=model_id,
    )


# ==============================================================================
# 1. RRFConfig Validation Tests
# ==============================================================================


def test_rrf_config_defaults() -> None:
    """Verify default RRF configuration matches approved specifications."""
    cfg = RRFConfig()
    assert cfg.k == 60
    assert cfg.dense_weight == 1.0
    assert cfg.lexical_weight == 1.0


def test_rrf_config_custom_valid() -> None:
    """Verify custom valid RRF configuration parameters."""
    cfg = RRFConfig(k=30, dense_weight=1.5, lexical_weight=0.5)
    assert cfg.k == 30
    assert cfg.dense_weight == 1.5
    assert cfg.lexical_weight == 0.5


@pytest.mark.parametrize("invalid_k", [0, -1, -60])
def test_rrf_config_invalid_k(invalid_k: int) -> None:
    """Verify k <= 0 raises a validation error."""
    with pytest.raises(ValidationError):
        RRFConfig(k=invalid_k)


def test_rrf_config_negative_weights() -> None:
    """Verify negative branch weights are rejected."""
    with pytest.raises(ValidationError):
        RRFConfig(dense_weight=-0.5)
    with pytest.raises(ValidationError):
        RRFConfig(lexical_weight=-0.1)


def test_rrf_config_all_zero_weights() -> None:
    """Verify having both weights equal to 0.0 is rejected."""
    with pytest.raises(ValidationError, match="must be strictly positive"):
        RRFConfig(dense_weight=0.0, lexical_weight=0.0)


def test_rrf_config_single_positive_weight() -> None:
    """Verify one zero weight is permitted if the other is positive."""
    cfg1 = RRFConfig(dense_weight=1.0, lexical_weight=0.0)
    assert cfg1.dense_weight == 1.0
    assert cfg1.lexical_weight == 0.0

    cfg2 = RRFConfig(dense_weight=0.0, lexical_weight=1.0)
    assert cfg2.dense_weight == 0.0
    assert cfg2.lexical_weight == 1.0


# ==============================================================================
# 2. RRF Algorithm & Exact Scoring Tests
# ==============================================================================


def test_rrf_exact_score_calculations() -> None:
    """Verify exact reciprocal rank fusion calculation across positions.

    Formula: RRF(d) = sum w_r / (k + rank_r)
    With k=60, w=1.0:
    - Candidate in both at rank 1: 1/(60+1) + 1/(60+1) = 2/61 ≈ 0.032786885
    - Candidate dense rank 1 only: 1/(60+1) = 1/61 ≈ 0.016393443
    - Candidate lexical rank 2 only: 1/(60+2) = 1/62 ≈ 0.016129032
    """
    chunk_a = _create_candidate_chunk(text="Chunk A", score=0.90, cosine_distance=0.10)
    chunk_b = _create_candidate_chunk(text="Chunk B", score=0.80, cosine_distance=0.20)
    chunk_c = _create_candidate_chunk(text="Chunk C", score=0.70, cosine_distance=0.30)

    # dense ranking: [chunk_a (rank 1), chunk_b (rank 2)]
    # lexical ranking: [chunk_a (rank 1), chunk_c (rank 2)]
    dense_list = [chunk_a, chunk_b]
    lexical_list = [
        LexicalRetrievedChunk(**chunk_a.model_dump(exclude={"model_id"}), model_id="postgresql-textsearch", rank=1),
        LexicalRetrievedChunk(**chunk_c.model_dump(exclude={"model_id"}), model_id="postgresql-textsearch", rank=2),
    ]

    cfg = RRFConfig(k=60, dense_weight=1.0, lexical_weight=1.0)
    fused = reciprocal_rank_fusion(dense_list, lexical_list, config=cfg)

    assert len(fused) == 3

    # Chunk A is rank 1 in both: score = 1/61 + 1/61 = 2/61
    expected_score_a = 2.0 / 61.0
    assert fused[0].chunk_id == chunk_a.chunk_id
    assert math.isclose(fused[0].rrf_score, expected_score_a, rel_tol=1e-6)
    assert fused[0].dense_rank == 1
    assert fused[0].lexical_rank == 1

    # Chunk B is rank 2 in dense only: score = 1/62
    expected_score_b = 1.0 / 62.0
    # Chunk C is rank 2 in lexical only: score = 1/62
    expected_score_c = 1.0 / 62.0

    # Remaining two both have score 1/62
    assert math.isclose(fused[1].rrf_score, expected_score_b, rel_tol=1e-6)
    assert math.isclose(fused[2].rrf_score, expected_score_c, rel_tol=1e-6)


def test_rrf_duplicate_deduplication_and_field_semantics() -> None:
    """Verify deduplication when candidate appears in both rankings, preserving distinct score semantics."""
    chunk_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    dense_chunk = _create_candidate_chunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        score=0.88,
        cosine_distance=0.12,
        model_id="mock-embedder-v1",
    )
    lexical_chunk = LexicalRetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        document_filename="test_doc.md",
        chunk_index=0,
        text="Sample chunk content for testing.",
        score=0.45,  # ts_rank_cd score
        cosine_distance=None,
        model_id="postgresql-textsearch",
        rank=3,
    )

    fused = reciprocal_rank_fusion([dense_chunk], [lexical_chunk], config=RRFConfig(k=60))

    assert len(fused) == 1
    item = fused[0]
    assert item.chunk_id == chunk_id
    assert item.dense_rank == 1
    assert item.lexical_rank == 1  # 1-based index in the passed lexical candidate list
    assert item.dense_score == 0.88
    assert item.lexical_score == 0.45
    assert item.cosine_distance == 0.12
    # Ensure RRF score is distinct from cosine similarity
    assert item.score == item.rrf_score
    assert item.model_id == "hybrid-rrf"


def test_rrf_candidates_in_only_one_ranking() -> None:
    """Verify candidates present in only one ranking have appropriate None fields."""
    chunk_dense_only = _create_candidate_chunk(text="Dense only")
    chunk_lexical_only = LexicalRetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_filename="doc.md",
        chunk_index=0,
        text="Lexical only",
        score=0.75,
        cosine_distance=None,
        model_id="postgresql-textsearch",
        rank=1,
    )

    fused = reciprocal_rank_fusion([chunk_dense_only], [chunk_lexical_only], config=RRFConfig(k=60))
    assert len(fused) == 2

    # Map by chunk_id
    fused_by_id = {c.chunk_id: c for c in fused}

    dense_item = fused_by_id[chunk_dense_only.chunk_id]
    assert dense_item.dense_rank == 1
    assert dense_item.dense_score == chunk_dense_only.score
    assert dense_item.cosine_distance == chunk_dense_only.cosine_distance
    assert dense_item.lexical_rank is None
    assert dense_item.lexical_score is None

    lex_item = fused_by_id[chunk_lexical_only.chunk_id]
    assert lex_item.dense_rank is None
    assert lex_item.dense_score is None
    assert lex_item.cosine_distance is None
    assert lex_item.lexical_rank == 1
    assert lex_item.lexical_score == 0.75


def test_rrf_empty_candidate_lists() -> None:
    """Verify empty dense list, empty lexical list, or both empty are handled gracefully."""
    chunk = _create_candidate_chunk()

    # Empty dense, non-empty lexical
    fused_lex_only = reciprocal_rank_fusion([], [chunk])
    assert len(fused_lex_only) == 1
    assert fused_lex_only[0].dense_rank is None
    assert fused_lex_only[0].lexical_rank == 1

    # Non-empty dense, empty lexical
    fused_dense_only = reciprocal_rank_fusion([chunk], [])
    assert len(fused_dense_only) == 1
    assert fused_dense_only[0].dense_rank == 1
    assert fused_dense_only[0].lexical_rank is None

    # Both empty
    fused_both_empty = reciprocal_rank_fusion([], [])
    assert fused_both_empty == []


def test_rrf_deterministic_tie_breaking() -> None:
    """Verify deterministic tie-breaking: rrf_score DESC, document_id ASC, chunk_index ASC."""
    doc_id_1 = uuid.UUID("11111111-1111-1111-1111-111111111111")
    doc_id_2 = uuid.UUID("22222222-2222-2222-2222-222222222222")

    # Chunk A: Doc 2, index 0, dense rank 1 (score 1/61)
    chunk_a = _create_candidate_chunk(document_id=doc_id_2, chunk_index=0, text="Chunk A")
    # Chunk B: Doc 1, index 1, lexical rank 1 (score 1/61)
    chunk_b = _create_candidate_chunk(document_id=doc_id_1, chunk_index=1, text="Chunk B")
    # Chunk C: Doc 1, index 0, lexical rank 2 (score 1/62)
    chunk_c = _create_candidate_chunk(document_id=doc_id_1, chunk_index=0, text="Chunk C")

    # Tie between Chunk A (1/61) and Chunk B (1/61)
    # Doc 1 is lexicographically smaller than Doc 2, so Chunk B must win the tie over Chunk A
    fused = reciprocal_rank_fusion([chunk_a], [chunk_b, chunk_c], config=RRFConfig(k=60))
    assert len(fused) == 3
    assert fused[0].chunk_id == chunk_b.chunk_id  # Doc 1 wins tie-break
    assert fused[1].chunk_id == chunk_a.chunk_id  # Doc 2 second
    assert fused[2].chunk_id == chunk_c.chunk_id  # Lower score (1/62) last

    # Now tie with same document_id, differing chunk_index
    chunk_d1 = _create_candidate_chunk(document_id=doc_id_1, chunk_index=5, text="Chunk D1")
    chunk_d2 = _create_candidate_chunk(document_id=doc_id_1, chunk_index=2, text="Chunk D2")
    fused_index_tie = reciprocal_rank_fusion([chunk_d1], [chunk_d2], config=RRFConfig(k=60))
    assert len(fused_index_tie) == 2
    # Both have score 1/61 and same doc_id, so chunk_index 2 beats chunk_index 5
    assert fused_index_tie[0].chunk_id == chunk_d2.chunk_id
    assert fused_index_tie[1].chunk_id == chunk_d1.chunk_id


def test_rrf_metadata_and_citation_preservation() -> None:
    """Verify all source metadata and citation attributes are faithfully preserved."""
    cid = uuid.uuid4()
    did = uuid.uuid4()
    chunk = RetrievedChunk(
        chunk_id=cid,
        document_id=did,
        document_filename="whitepaper.md",
        chunk_index=4,
        text="Detailed technical evidence passage.",
        score=0.91,
        cosine_distance=0.09,
        page_number=12,
        page_numbers=[12, 13],
        heading="Architecture Overview",
        heading_level=2,
        metadata={"tokens": 150, "author": "Research Team"},
        model_id="mock-embedder-v1",
    )

    fused = reciprocal_rank_fusion([chunk], [], config=RRFConfig(k=60))
    assert len(fused) == 1
    fc = fused[0]

    assert fc.chunk_id == cid
    assert fc.document_id == did
    assert fc.document_filename == "whitepaper.md"
    assert fc.chunk_index == 4
    assert fc.text == "Detailed technical evidence passage."
    assert fc.page_number == 12
    assert fc.page_numbers == [12, 13]
    assert fc.heading == "Architecture Overview"
    assert fc.heading_level == 2
    assert fc.metadata == {"tokens": 150, "author": "Research Team"}


def test_rrf_top_k_limiting() -> None:
    """Verify top_k parameter bounds the number of fused candidate chunks."""
    chunks = [_create_candidate_chunk(chunk_index=i, text=f"Chunk {i}") for i in range(10)]
    fused = reciprocal_rank_fusion(chunks, [], top_k=3)
    assert len(fused) == 3


def test_rrf_branch_weighting() -> None:
    """Verify branch weights alter relative ranking when ranks tie."""
    chunk_dense = _create_candidate_chunk(text="Dense chunk")
    chunk_lexical = _create_candidate_chunk(text="Lexical chunk")

    # With dense_weight=2.0 and lexical_weight=1.0:
    # Dense rank 1: 2.0 / 61 ≈ 0.03278
    # Lexical rank 1: 1.0 / 61 ≈ 0.01639
    cfg = RRFConfig(k=60, dense_weight=2.0, lexical_weight=1.0)
    fused = reciprocal_rank_fusion([chunk_dense], [chunk_lexical], config=cfg)
    assert fused[0].chunk_id == chunk_dense.chunk_id
    assert fused[1].chunk_id == chunk_lexical.chunk_id

    # With dense_weight=0.5 and lexical_weight=2.0:
    # Lexical rank 1 beats Dense rank 1
    cfg2 = RRFConfig(k=60, dense_weight=0.5, lexical_weight=2.0)
    fused2 = reciprocal_rank_fusion([chunk_dense], [chunk_lexical], config=cfg2)
    assert fused2[0].chunk_id == chunk_lexical.chunk_id
    assert fused2[1].chunk_id == chunk_dense.chunk_id


# ==============================================================================
# 3. RetrievalService Strategy Integration Tests
# ==============================================================================


def _seed_sample_database(
    db: Session,
    provider: DeterministicMockEmbeddingProvider | None = None,
) -> tuple[Document, list[Chunk]]:
    """Seed test document and chunks into the in-memory SQLite database."""
    emb_provider = provider or DeterministicMockEmbeddingProvider()
    doc = Document(
        id=uuid.uuid4(),
        original_filename="sample_guide.md",
        content_type="text/markdown",
        size_bytes=1000,
        sha256="c" * 64,
        storage_key="storage/sample_guide.md",
        status=DocumentStatus.READY,
    )
    db.add(doc)
    db.flush()

    texts = [
        "Hybrid retrieval combines dense semantic vector embeddings and lexical keywords.",
        "PostgreSQL full-text search uses tsvector and tsquery for exact term matching.",
        "Reciprocal Rank Fusion merges multiple ranked candidate lists without score calibration.",
    ]

    chunks = []
    for idx, text in enumerate(texts):
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=idx,
            text=text,
            token_count=len(text.split()),
            character_count=len(text),
            start_char_offset=0,
            end_char_offset=len(text),
            source_format="text/markdown",
            page_number=1,
            page_numbers=[1],
            heading="Section",
            heading_level=1,
        )
        db.add(chunk)
        db.flush()

        emb_vector = emb_provider.embed_query(text)
        embedding = ChunkEmbedding(
            chunk_id=chunk.id,
            document_id=doc.id,
            model_id=emb_provider.model_id,
            dimension=len(emb_vector),
            embedding=emb_vector,
        )
        db.add(embedding)
        chunks.append(chunk)

    db.commit()
    return doc, chunks


def test_retrieval_service_default_is_dense_only(db_session: Session) -> None:
    """Verify production default strategy is dense_only and executes dense vector search."""
    provider = DeterministicMockEmbeddingProvider()
    doc, chunks = _seed_sample_database(db_session, provider=provider)
    service = RetrievalService(db=db_session, provider=provider)

    assert service.strategy == RetrievalStrategy.DENSE_ONLY

    res = service.retrieve(query="semantic vector", top_k=2)
    assert res.model_id == provider.model_id
    assert res.returned_count == 2
    for chunk in res.results:
        assert isinstance(chunk, RetrievedChunk)
        assert chunk.cosine_distance is not None


def test_retrieval_service_lexical_only_strategy(db_session: Session) -> None:
    """Verify explicit lexical_only strategy delegates to LexicalRetrievalService."""
    provider = DeterministicMockEmbeddingProvider()
    doc, chunks = _seed_sample_database(db_session, provider=provider)
    service = RetrievalService(db=db_session, provider=provider)

    res = service.retrieve(
        query="PostgreSQL",
        top_k=2,
        strategy=RetrievalStrategy.LEXICAL_ONLY,
    )
    assert res.model_id == "postgresql-textsearch"
    assert res.returned_count >= 1
    assert "PostgreSQL" in res.results[0].text
    # Lexical chunks have cosine_distance == None
    assert res.results[0].cosine_distance is None


def test_retrieval_service_hybrid_rrf_strategy(db_session: Session) -> None:
    """Verify explicit hybrid_rrf strategy runs both branches and produces FusedRetrievedChunks."""
    provider = DeterministicMockEmbeddingProvider()
    doc, chunks = _seed_sample_database(db_session, provider=provider)
    service = RetrievalService(db=db_session, provider=provider)

    res = service.retrieve(
        query="Reciprocal Rank Fusion",
        top_k=3,
        strategy=RetrievalStrategy.HYBRID_RRF,
    )
    assert res.model_id == "hybrid-rrf"
    assert res.returned_count >= 1
    for chunk in res.results:
        assert isinstance(chunk, FusedRetrievedChunk)
        assert chunk.rrf_score > 0.0
        assert chunk.model_id == "hybrid-rrf"


def test_retrieval_service_invalid_strategy_rejected(db_session: Session) -> None:
    """Verify unknown strategy string raises ValueError."""
    provider = DeterministicMockEmbeddingProvider()
    service = RetrievalService(db=db_session, provider=provider)
    with pytest.raises(ValueError):
        service.retrieve(query="test", strategy="quantum_search")


# ==============================================================================
# 4. Strict Score Threshold Compatibility Boundary
# ==============================================================================


def test_rejection_of_score_threshold_on_hybrid_rrf(db_session: Session) -> None:
    """Verify supplying score_threshold with hybrid_rrf raises InvalidScoreThresholdError.

    Rationale: RRF scores are rank aggregations bounded in (0, 2/(k+1)], e.g. <= 0.0328.
    Applying a cosine similarity threshold (e.g. 0.55) would silently eliminate all candidates.
    """
    provider = DeterministicMockEmbeddingProvider()
    service = RetrievalService(db=db_session, provider=provider)
    with pytest.raises(InvalidScoreThresholdError, match="cannot be safely applied to fused RRF scores"):
        service.retrieve(
            query="test query",
            score_threshold=0.5,
            strategy=RetrievalStrategy.HYBRID_RRF,
        )


def test_rejection_of_score_threshold_on_lexical_only(db_session: Session) -> None:
    """Verify supplying cosine score_threshold with lexical_only raises InvalidScoreThresholdError."""
    provider = DeterministicMockEmbeddingProvider()
    service = RetrievalService(db=db_session, provider=provider)
    with pytest.raises(InvalidScoreThresholdError, match="cannot be applied to lexical retrieval"):
        service.retrieve(
            query="test query",
            score_threshold=0.5,
            strategy=RetrievalStrategy.LEXICAL_ONLY,
        )


def test_score_threshold_accepted_on_dense_only(db_session: Session) -> None:
    """Verify score_threshold continues to work as expected on dense_only strategy."""
    provider = DeterministicMockEmbeddingProvider()
    doc, chunks = _seed_sample_database(db_session, provider=provider)
    service = RetrievalService(db=db_session, provider=provider)

    # Valid threshold
    res = service.retrieve(
        query="dense retrieval",
        score_threshold=-0.5,
        strategy=RetrievalStrategy.DENSE_ONLY,
    )
    assert res.returned_count >= 1


# ==============================================================================
# 5. Context Construction & QA Integration Tests
# ==============================================================================


def test_context_builder_accepts_fused_chunks() -> None:
    """Verify ContextBuilder.build_context processes FusedRetrievedChunk without error."""
    chunk = _create_candidate_chunk()
    fused = reciprocal_rank_fusion([chunk], [], config=RRFConfig(k=60))

    builder = ContextBuilder()
    context = builder.build_context(fused)

    assert len(context.evidence_items) == 1
    assert context.evidence_items[0].text == chunk.text
    assert context.evidence_items[0].id == "1"
    # Mapping preserves chunk_id and allows cosine_distance
    mapping = context.mappings[0]
    assert mapping.chunk_id == chunk.chunk_id
    assert mapping.citation_marker == "[1]"


def test_qa_service_with_hybrid_strategy(db_session: Session) -> None:
    """Verify QuestionAnsweringService answers questions end-to-end using hybrid_rrf strategy."""
    provider = DeterministicMockEmbeddingProvider()
    doc, chunks = _seed_sample_database(db_session, provider=provider)
    retrieval_service = RetrievalService(db=db_session, provider=provider)
    qa_service = QuestionAnsweringService(
        retrieval_service=retrieval_service,
        generation_provider=DeterministicMockGenerator(),
    )

    response = qa_service.answer_question(
        query="How does Reciprocal Rank Fusion work?",
        top_k=3,
        strategy="hybrid_rrf",
    )

    assert not response.is_abstained
    assert response.has_citations
    assert response.is_valid_citations
    assert len(response.citations) >= 1
    assert response.retrieval_model_id == "hybrid-rrf"


def test_qa_service_with_lexical_strategy(db_session: Session) -> None:
    """Verify QuestionAnsweringService answers questions end-to-end using lexical_only strategy."""
    provider = DeterministicMockEmbeddingProvider()
    doc, chunks = _seed_sample_database(db_session, provider=provider)
    retrieval_service = RetrievalService(db=db_session, provider=provider)
    qa_service = QuestionAnsweringService(
        retrieval_service=retrieval_service,
        generation_provider=DeterministicMockGenerator(),
    )

    response = qa_service.answer_question(
        query="PostgreSQL tsvector",
        top_k=2,
        strategy="lexical_only",
    )

    assert not response.is_abstained
    assert response.has_citations
    assert response.is_valid_citations
    assert len(response.citations) >= 1
    assert response.retrieval_model_id == "postgresql-textsearch"


def test_qa_service_honest_abstention_on_zero_evidence_hybrid(db_session: Session) -> None:
    """Verify QuestionAnsweringService honestly abstains when hybrid retrieval returns no evidence."""
    provider = DeterministicMockEmbeddingProvider()
    retrieval_service = RetrievalService(db=db_session, provider=provider)
    qa_service = QuestionAnsweringService(
        retrieval_service=retrieval_service,
        generation_provider=DeterministicMockGenerator(),
    )

    # Empty DB has 0 chunks
    response = qa_service.answer_question(
        query="What is the airspeed velocity of an unladen swallow?",
        strategy="hybrid_rrf",
    )

    assert response.is_abstained
    assert response.abstention_reason == "no_evidence_found"
    assert response.retrieved_count == 0
    assert response.citations == []
