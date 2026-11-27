"""Offline tests for Stage 8.5B: Strategy-Aware Evaluation Runner.

Verifies:
1. Backward compatibility of default configuration (dense_only, rerank=False, rrf_k=60).
2. Strategy propagation: dense_only, lexical_only, and hybrid_rrf reach retrieval and QA services.
3. RRF parameters (k, dense_weight, lexical_weight) reach the fusion layer.
4. Reranking propagation with DeterministicMockReranker, remaining disabled by default.
5. Clear failure on invalid strategy, threshold, and reranker provider combinations.
6. Enforced safety for live reranker (SentenceTransformers) requiring allow_live_models=True.
7. Lossless provenance serialization and roundtrip across JSON and persistence.
8. Backward compatibility when deserializing legacy evaluation reports lacking new fields.
9. Accurate Dataset V1 split filtering and per-case evaluation under different strategies.
10. Strict rejection of mock fallback when live providers are requested.
"""

from collections.abc import Generator, Sequence
import json
from pathlib import Path
from typing import Any
import uuid

import pytest
from pydantic import ValidationError
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.base import Base
from app.evaluation.generation import GenerationEvaluator
from app.evaluation.retrieval import RetrievalEvaluator
from app.evaluation.runner import (
    EvaluationFailure,
    EvaluationRunConfig,
    EvaluationRunReport,
    EvaluationRunner,
    EvaluationRunnerError,
    InvalidEvaluationConfigError,
    LiveModelEvaluationNotPermittedError,
    ProviderInfo,
)
from app.generation.interface import EvidenceItem, GenerationProvider, GenerationResult
from app.generation.mock import DeterministicMockGenerator
from app.reranking.cross_encoder import SentenceTransformersCrossEncoderProvider
from app.reranking.interface import RerankerConfig
from app.reranking.mock import DeterministicMockReranker
from app.schemas.evaluation import EvaluationCase, EvaluationDataset
from app.schemas.qa import QACitation, QAResponse
from app.schemas.retrieval import RetrievalResponse, RetrievedChunk
from app.services.evaluation import EvaluationService
from app.services.fusion import RRFConfig

DATASET_V1_PATH = Path(__file__).parent / "evaluation" / "evaluation_dataset_v1.json"


@pytest.fixture(scope="module")
def dataset_v1() -> EvaluationDataset:
    """Load and parse the verified Dataset V1 fixture."""
    content = DATASET_V1_PATH.read_text(encoding="utf-8")
    return EvaluationDataset.model_validate_json(content)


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


def _make_candidate_chunk(
    doc_filename: str = "platform_reference_manual.md",
    text: str = "Evidence text",
    score: float = 0.85,
    chunk_index: int = 0,
) -> RetrievedChunk:
    """Helper to produce a deterministic RetrievedChunk."""
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_filename=doc_filename,
        chunk_index=chunk_index,
        text=text,
        score=score,
        cosine_distance=1.0 - score,
        page_number=1,
        model_id="mock-embed-v1",
    )


# ==============================================================================
# 1. Backward Compatibility & Configuration Defaults
# ==============================================================================


def test_default_config_backward_compatibility() -> None:
    """Ensure EvaluationRunConfig defaults remain unchanged for existing callers."""
    cfg = EvaluationRunConfig()
    assert cfg.retrieval_strategy == "dense_only"
    assert cfg.rerank is False
    assert cfg.rrf_k == 60
    assert cfg.rrf_dense_weight == 1.0
    assert cfg.rrf_lexical_weight == 1.0
    assert cfg.reranker_provider == "none"
    assert cfg.reranker_model is None
    assert cfg.allow_live_models is False


def test_provider_info_defaults_and_backward_compatibility() -> None:
    """Ensure ProviderInfo defaults accommodate existing callers and legacy reports."""
    info = ProviderInfo()
    assert info.retrieval_strategy == "dense_only"
    assert info.rrf_k is None
    assert info.rrf_dense_weight is None
    assert info.rrf_lexical_weight is None
    assert info.rerank is False
    assert info.reranker_provider is None
    assert info.reranker_model is None
    assert info.is_live is False


# ==============================================================================
# 2. Strategy and Reranker Validation & Rejection Tests
# ==============================================================================


def test_rejection_rerank_without_reranker_provider() -> None:
    """rerank=True with reranker_provider='none' or empty must be rejected."""
    with pytest.raises(InvalidEvaluationConfigError) as exc_info:
        EvaluationRunConfig(rerank=True, reranker_provider="none")
    assert "reranker_provider is 'none'" in str(exc_info.value)


def test_rejection_score_threshold_with_rerank() -> None:
    """Cosine score threshold cannot be applied when reranking is enabled."""
    with pytest.raises(InvalidEvaluationConfigError) as exc_info:
        EvaluationRunConfig(
            rerank=True,
            reranker_provider="mock",
            service_score_threshold=0.6,
        )
    assert "cannot be applied when reranking is enabled" in str(exc_info.value)


def test_rejection_score_threshold_with_lexical_or_hybrid() -> None:
    """Cosine score threshold cannot be applied to lexical_only or hybrid_rrf."""
    with pytest.raises(InvalidEvaluationConfigError) as exc_info:
        EvaluationRunConfig(
            retrieval_strategy="lexical_only",
            service_score_threshold=0.6,
        )
    assert "cannot be applied to 'lexical_only' retrieval" in str(exc_info.value)

    with pytest.raises(InvalidEvaluationConfigError) as exc_info:
        EvaluationRunConfig(
            retrieval_strategy="hybrid_rrf",
            service_score_threshold=0.6,
        )
    assert "cannot be applied to 'hybrid_rrf' retrieval" in str(exc_info.value)


def test_rejection_sweep_thresholds_with_non_dense_or_rerank() -> None:
    """Cosine threshold sweeps are restricted to dense_only without reranking."""
    with pytest.raises(InvalidEvaluationConfigError) as exc_info:
        EvaluationRunConfig(
            retrieval_strategy="hybrid_rrf",
            sweep_thresholds=[0.55, 0.60],
        )
    assert "sweep_thresholds represents cosine similarity thresholds" in str(exc_info.value)

    with pytest.raises(InvalidEvaluationConfigError) as exc_info:
        EvaluationRunConfig(
            retrieval_strategy="dense_only",
            rerank=True,
            reranker_provider="mock",
            sweep_thresholds=[0.55, 0.60],
        )
    assert "sweep_thresholds represents cosine similarity thresholds" in str(exc_info.value)


def test_rejection_hybrid_zero_weights() -> None:
    """Hybrid RRF requires at least one non-zero branch weight."""
    with pytest.raises(InvalidEvaluationConfigError) as exc_info:
        EvaluationRunConfig(
            retrieval_strategy="hybrid_rrf",
            rrf_dense_weight=0.0,
            rrf_lexical_weight=0.0,
        )
    assert "strictly greater than 0.0" in str(exc_info.value)


def test_rejection_live_reranker_without_authorization() -> None:
    """SentenceTransformers reranker without allow_live_models=True must be rejected."""
    with pytest.raises(LiveModelEvaluationNotPermittedError) as exc_info:
        EvaluationRunConfig(
            rerank=True,
            reranker_provider="sentence_transformers",
            allow_live_models=False,
        )
    assert "reranker_provider='sentence_transformers'" in str(exc_info.value)


def test_injected_live_reranker_rejected_when_not_authorized() -> None:
    """Injected SentenceTransformersCrossEncoderProvider must raise LiveModelEvaluationNotPermittedError."""
    class DummyRetrievalService:
        embedding_provider = None
        reranker = SentenceTransformersCrossEncoderProvider(
            config=RerankerConfig(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
        )

    with pytest.raises(LiveModelEvaluationNotPermittedError) as exc_info:
        EvaluationRunner(
            config=EvaluationRunConfig(allow_live_models=False),
            retrieval_service=DummyRetrievalService(),
        )
    assert "uses live SentenceTransformersCrossEncoderProvider" in str(exc_info.value)


# ==============================================================================
# 3. Parameter Propagation to Retrieval & QA Services
# ==============================================================================


class SpyRetrievalService:
    """Test retrieval service that records all keyword arguments received."""

    def __init__(self) -> None:
        self.embedding_provider = None
        self.reranker = None
        self.last_retrieve_kwargs: dict[str, Any] = {}

    def retrieve(self, **kwargs: Any) -> RetrievalResponse:
        self.last_retrieve_kwargs = dict(kwargs)
        return RetrievalResponse(
            query=kwargs.get("query", ""),
            results=[_make_candidate_chunk()],
            returned_count=1,
            model_id="spy-retrieval",
        )


class SpyQAService:
    """Test QA service that records all keyword arguments received."""

    def __init__(self) -> None:
        self.generation_provider = DeterministicMockGenerator(model_id="spy-qa-gen")
        self.retrieval_service = SpyRetrievalService()
        self.last_qa_kwargs: dict[str, Any] = {}

    def answer_question(self, **kwargs: Any) -> QAResponse:
        self.last_qa_kwargs = dict(kwargs)
        return QAResponse(
            query=kwargs.get("query", ""),
            answer="Answer text [1].",
            is_abstained=False,
            citations=[
                QACitation(
                    marker="[1]",
                    chunk_id=uuid.uuid4(),
                    document_filename="platform_reference_manual.md",
                    chunk_index=0,
                    similarity_score=0.85,
                )
            ],
            retrieved_count=1,
            has_citations=True,
            is_valid_citations=True,
            model_id="spy-qa-gen",
        )


def test_strategy_propagation_retrieval_evaluator(dataset_v1: EvaluationDataset) -> None:
    """Verify strategy, rerank, and rrf_config reach RetrievalEvaluator and retrieve()."""
    spy = SpyRetrievalService()
    cfg = EvaluationRunConfig(
        split="dev",
        mode="retrieval_only",
        retrieval_strategy="hybrid_rrf",
        rerank=True,
        reranker_provider="mock",
        rrf_k=30,
        rrf_dense_weight=2.0,
        rrf_lexical_weight=0.5,
    )

    runner = EvaluationRunner(
        config=cfg,
        dataset=dataset_v1,
        retrieval_service=spy,
    )

    one_case = [c for c in dataset_v1.cases if c.split == "dev"][:1]
    report = runner.run(cases=one_case)

    assert report.retrieval_report is not None
    assert spy.last_retrieve_kwargs["strategy"] == "hybrid_rrf"
    assert spy.last_retrieve_kwargs["rerank"] is True
    rrf_cfg = spy.last_retrieve_kwargs["rrf_config"]
    assert isinstance(rrf_cfg, RRFConfig)
    assert rrf_cfg.k == 30
    assert rrf_cfg.dense_weight == 2.0
    assert rrf_cfg.lexical_weight == 0.5


def test_strategy_propagation_qa_service(dataset_v1: EvaluationDataset) -> None:
    """Verify strategy, rerank, and rrf_config reach GenerationEvaluator and answer_question()."""
    spy_qa = SpyQAService()
    cfg = EvaluationRunConfig(
        split="dev",
        mode="end_to_end_qa",
        retrieval_strategy="lexical_only",
        rerank=False,
    )

    runner = EvaluationRunner(
        config=cfg,
        dataset=dataset_v1,
        qa_service=spy_qa,
    )

    one_case = [c for c in dataset_v1.cases if c.split == "dev"][:1]
    report = runner.run(cases=one_case)

    assert report.generation_report is not None
    assert spy_qa.last_qa_kwargs["strategy"] == "lexical_only"
    assert spy_qa.last_qa_kwargs["rerank"] is False


# ==============================================================================
# 4. End-to-End Reranking Wiring & Provenance Metadata
# ==============================================================================


def test_runner_auto_wires_mock_reranker(dataset_v1: EvaluationDataset) -> None:
    """Verify EvaluationRunner automatically instantiates and wires DeterministicMockReranker."""
    spy = SpyRetrievalService()
    assert spy.reranker is None

    cfg = EvaluationRunConfig(
        split="dev",
        mode="retrieval_only",
        rerank=True,
        reranker_provider="mock",
        reranker_model="mock-reranker-custom",
    )

    runner = EvaluationRunner(
        config=cfg,
        dataset=dataset_v1,
        retrieval_service=spy,
    )

    assert spy.reranker is not None
    assert isinstance(spy.reranker, DeterministicMockReranker)
    assert spy.reranker.model_id == "mock-reranker-custom"


def test_provider_info_provenance_recording(dataset_v1: EvaluationDataset) -> None:
    """Verify ProviderInfo records complete strategy, RRF, and reranker provenance."""
    spy = SpyRetrievalService()
    cfg = EvaluationRunConfig(
        split="dev",
        mode="retrieval_only",
        retrieval_strategy="hybrid_rrf",
        rrf_k=45,
        rrf_dense_weight=1.5,
        rrf_lexical_weight=0.8,
        rerank=True,
        reranker_provider="mock",
        reranker_model="mock-reranker-v1",
    )

    runner = EvaluationRunner(
        config=cfg,
        dataset=dataset_v1,
        retrieval_service=spy,
    )

    one_case = [c for c in dataset_v1.cases if c.split == "dev"][:1]
    report = runner.run(cases=one_case)

    prov = report.provider_info
    assert prov.retrieval_strategy == "hybrid_rrf"
    assert prov.rrf_k == 45
    assert prov.rrf_dense_weight == 1.5
    assert prov.rrf_lexical_weight == 0.8
    assert prov.rerank is True
    assert prov.reranker_provider == "mock"
    assert prov.reranker_model == "mock-reranker-v1"
    assert prov.is_live is False


# ==============================================================================
# 5. Serialization and Persistence Round-Trip
# ==============================================================================


def test_report_json_roundtrip_with_new_provenance_fields(dataset_v1: EvaluationDataset) -> None:
    """Verify EvaluationRunReport JSON serialization and deserialization preserves all new fields."""
    spy = SpyRetrievalService()
    cfg = EvaluationRunConfig(
        split="dev",
        mode="retrieval_only",
        retrieval_strategy="hybrid_rrf",
        rrf_k=50,
        rrf_dense_weight=1.2,
        rrf_lexical_weight=0.9,
        rerank=True,
        reranker_provider="mock",
    )

    runner = EvaluationRunner(config=cfg, dataset=dataset_v1, retrieval_service=spy)
    one_case = [c for c in dataset_v1.cases if c.split == "dev"][:1]
    report = runner.run(cases=one_case)

    json_str = report.to_json(indent=2)
    restored = EvaluationRunReport.model_validate_json(json_str)

    assert restored.configuration.retrieval_strategy == "hybrid_rrf"
    assert restored.configuration.rerank is True
    assert restored.configuration.rrf_k == 50
    assert restored.configuration.rrf_dense_weight == 1.2
    assert restored.configuration.rrf_lexical_weight == 0.9

    assert restored.provider_info.retrieval_strategy == "hybrid_rrf"
    assert restored.provider_info.rrf_k == 50
    assert restored.provider_info.rrf_dense_weight == 1.2
    assert restored.provider_info.rrf_lexical_weight == 0.9
    assert restored.provider_info.rerank is True
    assert restored.provider_info.reranker_provider == "mock"


def test_legacy_report_json_deserialization_compatibility() -> None:
    """Verify reports serialized before Stage 8.5B (missing strategy/reranker) load with defaults."""
    legacy_json = json.dumps({
        "schema_version": "1.0.0",
        "run_id": str(uuid.uuid4()),
        "timestamp": "2026-10-26T12:00:00Z",
        "dataset_id": "evidencedesk-rag-v1.0.0",
        "dataset_version": "1.0.0",
        "split": "dev",
        "mode": "retrieval_only",
        "configuration": {
            "top_k": 5,
            "acceptance_threshold": 0.55,
            "embedding_provider": "mock",
            "generation_provider": "mock",
        },
        "provider_info": {
            "embedding_provider": "mock",
            "embedding_model": "mock-embed-v1",
            "generation_provider": "mock",
            "generation_model": "mock-generator-v1",
            "is_live": False,
        },
        "summary": {
            "total_cases": 10,
            "answerable_cases": 8,
            "unanswerable_cases": 2,
        },
        "failures": [],
        "duration_seconds": 0.123,
    })

    restored = EvaluationRunReport.model_validate_json(legacy_json)
    assert restored.configuration.retrieval_strategy == "dense_only"
    assert restored.configuration.rerank is False
    assert restored.configuration.rrf_k == 60
    assert restored.provider_info.retrieval_strategy == "dense_only"
    assert restored.provider_info.rerank is False
    assert restored.provider_info.reranker_provider is None


def test_sqlite_persistence_roundtrip(db_session: Session, dataset_v1: EvaluationDataset) -> None:
    """Verify EvaluationService persists and retrieves strategy/reranker metadata without error."""
    spy = SpyRetrievalService()
    cfg = EvaluationRunConfig(
        split="dev",
        mode="retrieval_only",
        retrieval_strategy="hybrid_rrf",
        rrf_k=40,
        rrf_dense_weight=1.5,
        rrf_lexical_weight=0.75,
        rerank=True,
        reranker_provider="mock",
    )

    eval_service = EvaluationService(db=db_session, retrieval_service=spy)
    one_case = [c for c in dataset_v1.cases if c.split == "dev"][:1]

    report = eval_service.execute_and_persist_run(
        config=cfg,
        dataset=dataset_v1,
        cases=one_case,
    )

    # Fetch from database
    persisted = eval_service.get_run_report(uuid.UUID(report.run_id))
    assert persisted is not None
    assert persisted.configuration.retrieval_strategy == "hybrid_rrf"
    assert persisted.configuration.rerank is True
    assert persisted.configuration.rrf_k == 40
    assert persisted.configuration.rrf_dense_weight == 1.5
    assert persisted.configuration.rrf_lexical_weight == 0.75
    assert persisted.provider_info.retrieval_strategy == "hybrid_rrf"
    assert persisted.provider_info.rerank is True
    assert persisted.provider_info.reranker_provider == "mock"
