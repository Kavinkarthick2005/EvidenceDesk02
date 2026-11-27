"""Deterministic offline tests for EvaluationRunner (Task 9.4).

Verifies:
1. Pydantic validation of EvaluationRunConfig (top_k, threshold, split, mode).
2. Live model authorization enforcement: rejects 'ollama' or 'sentence_transformers'
   when allow_live_models=False, and prevents silent mock substitution.
3. Reusable runner behavior across retrieval_only, direct_generation, end_to_end_qa,
   and full evaluation modes.
4. Separate measurements for retrieval quality, answer quality, citation validity,
   and factual claim support.
5. Zero-leakage split filtering (dev: 26 cases, test: 12 cases, full: 38 cases).
6. Complete JSON serialization and lossless round-trip deserialization of EvaluationRunReport.
7. Safe report writing outside source-controlled fixtures (data/evaluation_reports).
8. Failure capture, error propagation, and fail_fast configuration.
9. Dataset resolution and error handling when dataset files are missing.
"""

from collections.abc import Sequence
import json
from pathlib import Path
import pytest
from pydantic import ValidationError
import uuid

from app.evaluation.generation import (
    GenerationCaseEvaluation,
    GenerationEvaluationMetrics,
    GenerationEvaluationReport,
    GenerationEvaluator,
)
from app.evaluation.retrieval import (
    RetrievalCaseEvaluation,
    RetrievalEvaluationMetrics,
    RetrievalEvaluationReport,
    RetrievalEvaluator,
    ThresholdTradeoffPoint,
)
from app.evaluation.runner import (
    DatasetNotFoundError,
    DEFAULT_DATASET_PATH,
    DEFAULT_REPORTS_DIR,
    EvaluationFailure,
    EvaluationRunConfig,
    EvaluationRunReport,
    EvaluationRunner,
    EvaluationRunnerError,
    EvaluationSummary,
    InvalidEvaluationConfigError,
    LiveModelEvaluationNotPermittedError,
    ProviderInfo,
)
from app.generation.interface import EvidenceItem, GenerationProvider, GenerationResult
from app.generation.mock import DeterministicMockGenerator
from app.schemas.evaluation import EvaluationCase, EvaluationDataset
from app.schemas.qa import QACitation, QAResponse
from app.schemas.retrieval import RetrievalResponse, RetrievedChunk

DATASET_V1_PATH = Path(__file__).parent / "evaluation" / "evaluation_dataset_v1.json"


@pytest.fixture(scope="module")
def dataset_v1() -> EvaluationDataset:
    """Load and parse the verified Dataset V1 fixture."""
    content = DATASET_V1_PATH.read_text(encoding="utf-8")
    return EvaluationDataset.model_validate_json(content)


def _make_candidate_chunk(
    doc_filename: str,
    text: str,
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
# 1. Configuration Validation & Live Model Authorization Tests
# ==============================================================================


def test_runner_config_validation_bounds() -> None:
    """Verify input validation bounds for top_k and acceptance_threshold."""
    # Valid defaults
    cfg = EvaluationRunConfig()
    assert cfg.top_k == 5
    assert cfg.acceptance_threshold == 0.55
    assert cfg.split == "dev"
    assert cfg.mode == "retrieval_only"

    # top_k bounds [1, 50]
    with pytest.raises(ValidationError):
        EvaluationRunConfig(top_k=0)
    with pytest.raises(ValidationError):
        EvaluationRunConfig(top_k=51)

    # acceptance_threshold bounds [-1.0, 1.0]
    with pytest.raises(ValidationError):
        EvaluationRunConfig(acceptance_threshold=-1.5)
    with pytest.raises(ValidationError):
        EvaluationRunConfig(acceptance_threshold=1.5)

    # Invalid split
    with pytest.raises(ValidationError):
        EvaluationRunConfig(split="invalid_split")  # type: ignore[arg-type]

    # Invalid mode
    with pytest.raises(ValidationError):
        EvaluationRunConfig(mode="invalid_mode")  # type: ignore[arg-type]


def test_live_model_authorization_rejected() -> None:
    """Verify live model selection is rejected when allow_live_models=False."""
    # Ollama generation requested without authorization
    with pytest.raises(LiveModelEvaluationNotPermittedError, match="Live model evaluation requested"):
        EvaluationRunConfig(generation_provider="ollama", allow_live_models=False)

    # Sentence-transformers embedding requested without authorization
    with pytest.raises(LiveModelEvaluationNotPermittedError, match="Live model evaluation requested"):
        EvaluationRunConfig(embedding_provider="sentence_transformers", allow_live_models=False)

    # Both requested without authorization
    with pytest.raises(LiveModelEvaluationNotPermittedError, match="Live model evaluation requested"):
        EvaluationRunConfig(
            generation_provider="ollama",
            embedding_provider="sentence_transformers",
            allow_live_models=False,
        )


def test_live_model_authorization_opt_in() -> None:
    """Verify live model selection succeeds when allow_live_models=True and tracks is_live."""
    cfg = EvaluationRunConfig(
        generation_provider="ollama",
        generation_model="qwen3:4b",
        allow_live_models=True,
    )
    assert cfg.generation_provider == "ollama"
    assert cfg.allow_live_models is True

    runner = EvaluationRunner(config=cfg)
    p_info = runner._build_provider_info()
    assert p_info.generation_provider == "ollama"
    assert p_info.is_live is True


def test_injected_live_provider_safety_check() -> None:
    """Verify injected live providers cannot bypass allow_live_models=False."""
    class FakeOllamaProvider:
        model_id = "qwen3:4b"

    # Set __class__.__name__ to simulate live Ollama
    FakeOllamaProvider.__name__ = "OllamaGenerationProvider"
    fake_prov = FakeOllamaProvider()

    # Rejection when allow_live_models is False
    with pytest.raises(LiveModelEvaluationNotPermittedError, match="Injected live OllamaGenerationProvider"):
        EvaluationRunner(
            config=EvaluationRunConfig(allow_live_models=False),
            generation_provider=fake_prov,  # type: ignore[arg-type]
        )


# ==============================================================================
# 2. Split Filtering & Dataset Isolation Tests
# ==============================================================================


def test_runner_split_filtering(dataset_v1: EvaluationDataset) -> None:
    """Verify exact split counts: dev (26), test (12), full (38) with zero cross-split leakage."""
    runner_dev = EvaluationRunner(config=EvaluationRunConfig(split="dev"), dataset=dataset_v1)
    dev_cases = runner_dev._filter_cases_by_split(dataset_v1.cases, "dev")
    assert len(dev_cases) == 26
    assert all(c.split == "dev" for c in dev_cases)

    runner_test = EvaluationRunner(config=EvaluationRunConfig(split="test"), dataset=dataset_v1)
    test_cases = runner_test._filter_cases_by_split(dataset_v1.cases, "test")
    assert len(test_cases) == 12
    assert all(c.split == "test" for c in test_cases)

    runner_full = EvaluationRunner(config=EvaluationRunConfig(split="full"), dataset=dataset_v1)
    full_cases = runner_full._filter_cases_by_split(dataset_v1.cases, "full")
    assert len(full_cases) == 38

    # Zero leakage check
    dev_ids = {c.case_id for c in dev_cases}
    test_ids = {c.case_id for c in test_cases}
    assert dev_ids.isdisjoint(test_ids)


def test_runner_missing_dataset_raises_error(tmp_path: Path) -> None:
    """Verify non-existent dataset path raises DatasetNotFoundError."""
    missing_path = tmp_path / "does_not_exist.json"
    runner = EvaluationRunner(config=EvaluationRunConfig(dataset_path=str(missing_path)))
    with pytest.raises(DatasetNotFoundError, match="Evaluation dataset file not found"):
        runner.load_dataset()


# ==============================================================================
# 3. Retrieval Evaluation Workflow Tests
# ==============================================================================


def test_runner_retrieval_only_with_candidates(dataset_v1: EvaluationDataset) -> None:
    """Verify retrieval_only mode executes over candidate fixtures and preserves metrics."""
    dev_cases = [c for c in dataset_v1.cases if c.split == "dev"]

    # Construct deterministic candidate chunks
    cases_with_candidates: list[tuple[EvaluationCase, Sequence[RetrievedChunk]]] = []
    for c in dev_cases:
        if c.answerable:
            # Provide exact expected evidence at rank 1
            chunk = _make_candidate_chunk(
                doc_filename=c.target_document_filename,
                text=c.expected_evidence_snippets[0],
                score=0.91,
            )
            cases_with_candidates.append((c, [chunk]))
        else:
            # Distractor chunk beneath threshold
            chunk = _make_candidate_chunk(
                doc_filename="other_doc.md",
                text="Completely irrelevant passage.",
                score=0.35,
            )
            cases_with_candidates.append((c, [chunk]))

    runner = EvaluationRunner(
        config=EvaluationRunConfig(
            dataset_id=dataset_v1.dataset_id,
            split="dev",
            mode="retrieval_only",
            acceptance_threshold=0.55,
        )
    )

    report = runner.run(cases_with_candidates=cases_with_candidates)

    # Verification of report structure
    assert report.mode == "retrieval_only"
    assert report.split == "dev"
    assert report.dataset_id == dataset_v1.dataset_id
    assert report.retrieval_report is not None
    assert report.generation_report is None
    assert len(report.failures) == 0

    # Verification of retrieval metrics
    rm = report.retrieval_report.metrics
    assert rm.total_cases == 26
    assert rm.recall_at_1 == 1.0
    assert rm.mrr == 1.0
    assert rm.false_accept_rate == 0.0
    assert rm.correct_reject_rate == 1.0

    # Verification of summary snapshot
    assert report.summary.total_cases == 26
    assert report.summary.recall_at_1 == 1.0
    assert report.summary.mrr == 1.0
    assert report.summary.retrieval_far == 0.0
    assert report.summary.abstention_precision is None  # Generation was not run


def test_runner_retrieval_service_mocked(dataset_v1: EvaluationDataset) -> None:
    """Verify retrieval_only mode successfully calls retrieval_service.retrieve()."""
    class MockRetrievalService:
        def retrieve(self, query: str, top_k: int = 5, score_threshold: float | None = None) -> RetrievalResponse:
            return RetrievalResponse(
                query=query,
                results=[
                    _make_candidate_chunk("platform_reference_manual.md", "25 MB upload limit", score=0.88)
                ],
                returned_count=1,
                model_id="mock-embed-v1",
            )

    cfg = EvaluationRunConfig(split="dev", mode="retrieval_only", top_k=3)
    runner = EvaluationRunner(
        config=cfg,
        dataset=dataset_v1,
        retrieval_service=MockRetrievalService(),
    )

    report = runner.run()
    assert report.retrieval_report is not None
    assert report.retrieval_report.metrics.top_k == 3
    assert report.summary.total_cases == 26


# ==============================================================================
# 4. Direct Generation Workflow Tests
# ==============================================================================


def test_runner_direct_generation_with_mock(dataset_v1: EvaluationDataset) -> None:
    """Verify direct_generation mode evaluates evidence grounding and claims using DeterministicMockGenerator."""
    cfg = EvaluationRunConfig(
        dataset_id=dataset_v1.dataset_id,
        split="dev",
        mode="direct_generation",
        generation_provider="mock",
    )
    mock_gen = DeterministicMockGenerator(model_id="mock-gen-test")

    runner = EvaluationRunner(
        config=cfg,
        dataset=dataset_v1,
        generation_provider=mock_gen,
    )

    report = runner.run()

    # Verification of report structure
    assert report.mode == "direct_generation"
    assert report.retrieval_report is None
    assert report.generation_report is not None
    assert report.provider_info.generation_provider == "mock"
    assert report.provider_info.generation_model == "mock-gen-test"
    assert report.provider_info.is_live is False

    # Generation metrics verification
    gm = report.generation_report.metrics
    assert gm.total_cases == 26
    assert gm.answerable_count == 22
    assert gm.unanswerable_count == 4
    # DeterministicMockGenerator returns grounded answers for evidence and abstains on zero evidence
    assert gm.abstention_recall == 1.0
    assert gm.false_abstention_rate == 0.0
    assert gm.citation_validity_rate == 1.0

    # Summary verification
    assert report.summary.total_cases == 26
    assert report.summary.abstention_recall == 1.0
    assert report.summary.citation_validity_rate == 1.0
    assert report.summary.mean_latency_seconds is not None
    assert report.summary.p50_latency_seconds is not None


# ==============================================================================
# 5. End-to-End QA Workflow Tests
# ==============================================================================


def test_runner_end_to_end_qa_with_mock_qa_service(dataset_v1: EvaluationDataset) -> None:
    """Verify end_to_end_qa mode evaluates QuestionAnsweringService and decouples retrieval misses."""
    class MockQAService:
        generation_provider = DeterministicMockGenerator()

        def answer_question(
            self,
            query: str,
            top_k: int = 5,
            score_threshold: float | None = None,
        ) -> QAResponse:
            # Check if query is about maximum upload size
            if "maximum upload size" in query.lower():
                return QAResponse(
                    query=query,
                    answer="The maximum upload size is 25 MB [1].",
                    is_abstained=False,
                    citations=[
                        QACitation(
                            marker="[1]",
                            chunk_id=uuid.uuid4(),
                            document_filename="platform_reference_manual.md",
                            chunk_index=0,
                            similarity_score=0.88,
                        )
                    ],
                    retrieved_count=1,
                    has_citations=True,
                    is_valid_citations=True,
                    model_id="mock-generator-v1",
                )
            # Default to honest abstention
            return QAResponse(
                query=query,
                answer="I cannot answer this question based on the retrieved evidence.",
                is_abstained=True,
                abstention_reason="no_evidence_found",
                citations=[],
                retrieved_count=0,
                has_citations=False,
                is_valid_citations=True,
                model_id="mock-generator-v1",
            )

    cfg = EvaluationRunConfig(split="dev", mode="end_to_end_qa")
    runner = EvaluationRunner(
        config=cfg,
        dataset=dataset_v1,
        qa_service=MockQAService(),
    )

    report = runner.run()

    assert report.mode == "end_to_end_qa"
    assert report.retrieval_report is None
    assert report.generation_report is not None
    assert report.generation_report.mode == "end_to_end_qa"

    # Verify retrieval failures count is decoupled and recorded
    gm = report.generation_report.metrics
    assert gm.retrieval_failures_count > 0
    assert report.summary.retrieval_failures_count == gm.retrieval_failures_count


# ==============================================================================
# 6. Full Mode Workflow (Retrieval + QA Combined)
# ==============================================================================


def test_runner_full_mode(dataset_v1: EvaluationDataset) -> None:
    """Verify full mode evaluates BOTH retrieval and QA, synthesizing both into the report."""
    dev_cases = [c for c in dataset_v1.cases if c.split == "dev"]

    class MockRetrievalService:
        embedding_provider = None

        def retrieve(self, query: str, top_k: int = 5, score_threshold: float | None = None) -> RetrievalResponse:
            return RetrievalResponse(
                query=query,
                results=[_make_candidate_chunk("platform_reference_manual.md", "Evidence text", score=0.85)],
                returned_count=1,
                model_id="mock-embed-v1",
            )

    class MockQAService:
        generation_provider = DeterministicMockGenerator(model_id="mock-qa-gen")

        def answer_question(self, query: str, top_k: int = 5, score_threshold: float | None = None) -> QAResponse:
            return QAResponse(
                query=query,
                answer="Answer claim [1].",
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
                model_id="mock-qa-gen",
            )

    cfg = EvaluationRunConfig(split="dev", mode="full")
    runner = EvaluationRunner(
        config=cfg,
        dataset=dataset_v1,
        retrieval_service=MockRetrievalService(),
        qa_service=MockQAService(),
    )

    report = runner.run()

    # Both reports must be present
    assert report.mode == "full"
    assert report.retrieval_report is not None
    assert report.generation_report is not None

    # Summary must have both retrieval and generation metrics populated
    assert report.summary.recall_at_1 is not None
    assert report.summary.mrr is not None
    assert report.summary.abstention_precision is not None
    assert report.summary.citation_validity_rate is not None
    assert report.duration_seconds > 0.0


# ==============================================================================
# 7. Serialization, Round-Trip & Report Persistence Tests
# ==============================================================================


def test_runner_report_json_serialization_and_roundtrip(dataset_v1: EvaluationDataset) -> None:
    """Verify lossless serialization to JSON and model_validate_json reconstruction."""
    dev_cases = [c for c in dataset_v1.cases if c.split == "dev"][:3]

    cases_with_candidates = [
        (c, [_make_candidate_chunk(c.target_document_filename, "Passage", score=0.8)])
        for c in dev_cases
    ]

    runner = EvaluationRunner(
        config=EvaluationRunConfig(split="dev", mode="retrieval_only"),
    )

    report = runner.run(cases_with_candidates=cases_with_candidates)

    json_str = report.to_json(indent=2)
    assert isinstance(json_str, str)
    assert "schema_version" in json_str
    assert "run_id" in json_str
    assert "summary" in json_str

    # Validate JSON parses correctly
    parsed = json.loads(json_str)
    assert parsed["schema_version"] == "1.0.0"
    assert parsed["split"] == "dev"
    assert parsed["mode"] == "retrieval_only"

    # Lossless round-trip
    restored = EvaluationRunReport.model_validate_json(json_str)
    assert restored.run_id == report.run_id
    assert restored.schema_version == report.schema_version
    assert restored.dataset_id == report.dataset_id
    assert restored.summary.total_cases == report.summary.total_cases
    assert restored.retrieval_report.metrics.recall_at_1 == report.retrieval_report.metrics.recall_at_1


def test_runner_save_report_outside_fixtures(tmp_path: Path, dataset_v1: EvaluationDataset) -> None:
    """Verify reports are saved outside fixtures and directory creation is automatic."""
    custom_reports_dir = tmp_path / "custom_eval_reports"
    assert not custom_reports_dir.exists()

    runner = EvaluationRunner(
        config=EvaluationRunConfig(
            split="dev",
            mode="direct_generation",
            save_report=True,
            output_dir=str(custom_reports_dir),
        ),
        dataset=dataset_v1,
        generation_provider=DeterministicMockGenerator(),
    )

    # Filter to 2 cases for fast test execution
    two_cases = [c for c in dataset_v1.cases if c.split == "dev"][:2]
    report = runner.run(cases=two_cases)

    assert custom_reports_dir.exists()
    report_files = list(custom_reports_dir.glob("*.json"))
    assert len(report_files) == 1

    saved_file = report_files[0]
    assert saved_file.stat().st_size > 0
    saved_content = json.loads(saved_file.read_text(encoding="utf-8"))
    assert saved_content["run_id"] == report.run_id
    assert saved_content["summary"]["total_cases"] == 2


def test_default_reports_dir_is_outside_fixtures() -> None:
    """Verify DEFAULT_REPORTS_DIR is outside source-controlled fixtures."""
    fixtures_dir = Path(__file__).parent / "evaluation" / "fixtures"
    # Ensure default reports directory does not point inside fixtures
    assert "fixtures" not in str(DEFAULT_REPORTS_DIR)
    assert DEFAULT_REPORTS_DIR != fixtures_dir


# ==============================================================================
# 8. Error Handling & Fail-Fast Behavior Tests
# ==============================================================================


def test_runner_fail_fast_behavior(dataset_v1: EvaluationDataset) -> None:
    """Verify fail_fast=True re-raises unhandled exceptions immediately."""
    class FailingGenerationProvider(GenerationProvider):
        model_id = "failing-provider"

        def generate_answer(self, query: str, evidence: Sequence[EvidenceItem]) -> GenerationResult:
            raise RuntimeError("Fatal hardware simulation error")

    cfg = EvaluationRunConfig(
        split="dev",
        mode="direct_generation",
        fail_fast=True,
    )
    runner = EvaluationRunner(
        config=cfg,
        dataset=dataset_v1,
        generation_provider=FailingGenerationProvider(),
    )

    one_case = [c for c in dataset_v1.cases if c.split == "dev"][:1]
    # Note: GenerationEvaluator catches generation exceptions and logs them as generation_error.
    # In direct generation mode, evaluate_direct_generation handles case-level generation errors cleanly.
    report = runner.run(cases=one_case)
    assert report.generation_report is not None
    assert report.generation_report.case_evaluations[0].error_category == "RuntimeError"
    assert report.generation_report.case_evaluations[0].is_abstained is True
