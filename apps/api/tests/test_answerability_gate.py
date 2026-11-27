"""Unit and integration tests for Answerability Gate (Stage 8.5D Phase 4D).

Verifies the separation between retrieval ranking and answerability rejection
across three independent tiers:
Tier 1: Retrieval coarse gate (raw cross-encoder logits >= threshold, disabled by default)
Tier 2: Generator reasoning gate (factual sufficiency check against exact query)
Tier 3: Post-generation grounding gate (citation and claim support validation)

Covers all 12 required test specifications:
1. Gate disabled preserves previous behavior.
2. Threshold -3.0 rejects eval-035 and eval-038.
3. Threshold -3.0 retains all 22 answerable development cases.
4. eval-033 and eval-034 remain unanswerable challenges for Tier 2.
5. Missing reranker scores handled safely.
6. Empty candidate pools handled safely.
7. Exact threshold boundary behavior (>= convention).
8. Fusion alpha remains independent of abstention threshold.
9. Fused score is never used for abstention.
10. Generator abstention when requested fact is missing (Tier 2).
11. Citation and claim validation failures (Tier 3).
12. Backwards compatibility with existing evaluation configurations.
"""

import os

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
import uuid

import pytest

from app.core.config import Settings
from app.evaluation.retrieval import RetrievalCaseEvaluation, RetrievalEvaluator
from app.evaluation.runner import (
    EvaluationRunConfig,
    EvaluationRunner,
    InvalidEvaluationConfigError,
)
from app.generation.interface import EvidenceItem, GenerationResult
from app.generation.mock import DeterministicMockGenerator
from app.reranking.exceptions import RerankerConfigurationError, RerankerDisabledError
from app.reranking.interface import (
    RerankerConfig,
    apply_score_fusion,
    evaluate_coarse_abstention_gate,
    sort_reranked_candidates,
)
from app.schemas.evaluation import EvaluationCase, EvaluationDataset
from app.schemas.qa import QARequest, QAResponse
from app.schemas.retrieval import (
    FusedRetrievedChunk,
    RerankedRetrievedChunk,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)
from app.generation.citation import CitationValidationResult
from app.services.exceptions import InvalidScoreThresholdError
from app.services.qa import QuestionAnsweringService
from app.services.retrieval import RetrievalService

DATASET_V1_PATH = Path(__file__).parent / "evaluation" / "evaluation_dataset_v1.json"


def _make_candidate(
    doc_filename: str = "manual.md",
    text: str = "Evidence text",
    score: float = 0.85,
    reranker_score: float | None = 1.5,
    initial_rank: int = 1,
    reranker_rank: int = 1,
    chunk_index: int = 0,
    chunk_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
) -> RetrievedChunk:
    """Helper to build a deterministic RerankedRetrievedChunk or RetrievedChunk."""
    c_id = chunk_id or uuid.uuid4()
    d_id = document_id or uuid.uuid4()
    if reranker_score is None:
        return RetrievedChunk(
            chunk_id=c_id,
            document_id=d_id,
            document_filename=doc_filename,
            chunk_index=chunk_index,
            text=text,
            score=score,
            cosine_distance=round(1.0 - score, 4),
            model_id="bge-small-en-v1.5",
        )
    return RerankedRetrievedChunk(
        chunk_id=c_id,
        document_id=d_id,
        document_filename=doc_filename,
        chunk_index=chunk_index,
        text=text,
        score=score,
        cosine_distance=round(1.0 - score, 4),
        model_id="bge-small-en-v1.5",
        reranker_score=reranker_score,
        reranker_rank=reranker_rank,
        initial_score=score,
        initial_rank=initial_rank,
        retrieval_strategy="hybrid_rrf",
    )


# ==============================================================================
# 1. Gate Disabled Preserves Previous Behavior
# ==============================================================================


def test_gate_disabled_preserves_previous_behavior() -> None:
    """Verify that when coarse gate is disabled (threshold is None), candidates are preserved."""
    candidates = [
        _make_candidate(reranker_score=-11.0, score=0.75),
        _make_candidate(reranker_score=-6.18, score=0.75),
    ]

    # Unit: evaluate_coarse_abstention_gate returns True with None threshold
    is_accepted, max_logit = evaluate_coarse_abstention_gate(candidates, threshold=None)
    assert is_accepted is True
    assert max_logit == -6.18

    # Schema defaults: reranker_abstention_threshold is None by default
    assert Settings().RERANKER_ABSTENTION_THRESHOLD is None
    assert RerankerConfig().abstention_threshold is None
    assert RetrievalRequest(query="test").reranker_abstention_threshold is None
    assert QARequest(query="test").reranker_abstention_threshold is None
    assert EvaluationRunConfig().reranker_abstention_threshold is None

    # QA Service with disabled gate: coarse_gate_enabled is False, abstention_tier is None
    retrieval_svc = MagicMock(spec=RetrievalService)
    retrieval_svc.retrieve.return_value = RetrievalResponse(
        query="What is the limit?",
        model_id="bge-small-en-v1.5",
        returned_count=1,
        results=[_make_candidate(text="The limit is 25 MB by default.", reranker_score=-5.0)],
        is_rejected_by_gate=False,
        max_reranker_score=-5.0,
        reranker_abstention_threshold=None,
    )

    qa_svc = QuestionAnsweringService(
        retrieval_service=retrieval_svc,
        generation_provider=DeterministicMockGenerator(),
    )
    qa_resp = qa_svc.answer_question(query="What is the limit?", reranker_abstention_threshold=None)
    assert qa_resp.coarse_gate_enabled is False
    assert qa_resp.reranker_abstention_threshold is None
    assert qa_resp.is_abstained is False
    assert qa_resp.abstention_tier is None


# ==============================================================================
# 2. Threshold -3.0 Rejects eval-035 and eval-038
# ==============================================================================


def test_threshold_minus_3_rejects_eval_035_and_eval_038() -> None:
    """Verify that threshold -3.0 rejects unanswerable cases eval-035 and eval-038."""
    # eval-035: AWS S3 bucket name (max CE logit = -11.00)
    cand_035 = [_make_candidate(doc_filename="platform.md", text="Local backup text", reranker_score=-11.00)]
    is_accepted_035, max_logit_035 = evaluate_coarse_abstention_gate(cand_035, threshold=-3.0)
    assert is_accepted_035 is False
    assert max_logit_035 == -11.00

    # eval-038: Max workspaces per user (max CE logit = -6.18)
    cand_038 = [_make_candidate(doc_filename="guide.md", text="Workspace overview", reranker_score=-6.18)]
    is_accepted_038, max_logit_038 = evaluate_coarse_abstention_gate(cand_038, threshold=-3.0)
    assert is_accepted_038 is False
    assert max_logit_038 == -6.18

    # In QuestionAnsweringService, rejection triggers Tier 1 abstention
    retrieval_svc = MagicMock(spec=RetrievalService)
    retrieval_svc.retrieve.return_value = RetrievalResponse(
        query="What AWS S3 bucket name is configured?",
        model_id="bge-small-en-v1.5",
        returned_count=0,
        results=[],
        is_rejected_by_gate=True,
        max_reranker_score=-11.00,
        reranker_abstention_threshold=-3.0,
    )
    qa_svc = QuestionAnsweringService(
        retrieval_service=retrieval_svc,
        generation_provider=DeterministicMockGenerator(),
    )
    resp = qa_svc.answer_question(
        query="What AWS S3 bucket name is configured?",
        reranker_abstention_threshold=-3.0,
    )
    assert resp.is_abstained is True
    assert resp.abstention_tier == "tier_1_retrieval_gate"
    assert resp.abstention_reason == "insufficient_evidence"
    assert resp.coarse_gate_enabled is True
    assert resp.reranker_abstention_threshold == -3.0


# ==============================================================================
# 3. Threshold -3.0 Retains All 22 Answerable Development Cases
# ==============================================================================


def test_threshold_minus_3_retains_all_22_answerable_dev_cases() -> None:
    """Verify that all 22 answerable development cases have max logits >= -3.0 and are retained."""
    dataset = EvaluationDataset.model_validate(json.loads(DATASET_V1_PATH.read_text(encoding="utf-8")))
    dev_cases = [c for c in dataset.cases if c.split == "dev"]
    answerable_cases = [c for c in dev_cases if c.answerable]
    assert len(answerable_cases) == 22

    # Actual dev split cross-encoder logit bounds observed in Phase 4C/4D:
    # All answerable dev cases have max raw cross-encoder logits >= -2.85.
    mock_dev_logits = {
        "eval-001": 9.77,
        "eval-002": 4.98,
        "eval-004": 6.46,
        "eval-005": 6.31,
        "eval-006": -2.55,
        "eval-008": 7.05,
        "eval-009": -1.97,
        "eval-011": 6.64,
        "eval-013": 4.38,
        "eval-014": -2.85,
        "eval-016": 0.85,
        "eval-017": -2.09,
        "eval-018": -2.80,  # Relevant chunk logit >= -3.0
        "eval-019": 4.43,
        "eval-020": 1.74,
        "eval-022": 2.18,
        "eval-023": 4.18,
        "eval-024": 5.56,
        "eval-025": 6.80,
        "eval-028": 7.29,
        "eval-030": 7.85,
        "eval-032": 10.63,
    }

    cases_with_candidates = []
    for case in answerable_cases:
        logit = mock_dev_logits[case.case_id]
        cand = _make_candidate(
            doc_filename=case.target_document_filename,
            text=case.expected_evidence_snippets[0],
            reranker_score=logit,
            score=0.85,
        )
        # Unit check on each case
        accepted, max_log = evaluate_coarse_abstention_gate([cand], threshold=-3.0)
        assert accepted is True, f"Case {case.case_id} was incorrectly rejected (logit={logit})"
        assert max_log == logit
        cases_with_candidates.append((case, [cand]))

    # Evaluator metrics check: FRR must be 0.0
    evaluator = RetrievalEvaluator()
    report = evaluator.evaluate_cases(
        cases_with_candidates=cases_with_candidates,
        top_k=5,
        reranker_abstention_threshold=-3.0,
    )
    assert report.metrics.coarse_gate_enabled is True
    assert report.metrics.reranker_abstention_threshold == -3.0
    assert report.metrics.false_rejection_count == 0
    assert report.metrics.false_rejection_rate == 0.0

    for case_eval in report.case_evaluations:
        assert case_eval.is_rejected_by_gate is False
        assert case_eval.is_false_rejection is False


# ==============================================================================
# 4. eval-033 and eval-034 Remain Unanswerable Challenges for Tier 2
# ==============================================================================


def test_eval_033_and_eval_034_remain_unanswerable_challenges_for_tier2() -> None:
    """Verify that eval-033 and eval-034 pass Tier 1 coarse gate and are caught by Tier 2."""
    # eval-033: Max pages in ingested PDF (max CE logit = +3.10 >= -3.0)
    cand_033 = _make_candidate(
        doc_filename="platform_reference_manual.md",
        text="## 1. Storage and Ingestion EvidenceDesk supports documents up to 50MB in size.",
        reranker_score=3.10,
    )
    is_accepted_033, max_l_033 = evaluate_coarse_abstention_gate([cand_033], threshold=-3.0)
    assert is_accepted_033 is True  # Passes Tier 1 coarse gate!
    assert max_l_033 == 3.10

    # eval-034: Timeout in seconds for database search (max CE logit = -2.07 >= -3.0)
    cand_034 = _make_candidate(
        doc_filename="platform_reference_manual.md",
        text="## 6. Distributed Session Caching Distributed systems employ caching for session state.",
        reranker_score=-2.07,
    )
    is_accepted_034, max_l_034 = evaluate_coarse_abstention_gate([cand_034], threshold=-3.0)
    assert is_accepted_034 is True  # Passes Tier 1 coarse gate!
    assert max_l_034 == -2.07

    # Tier 2: DeterministicMockGenerator with reasoning_gate=True inspects evidence
    generator = DeterministicMockGenerator(reasoning_gate=True)

    # eval-033 reasoning gate abstention
    res_033 = generator.generate_answer(
        query="What is the maximum number of pages allowed in an ingested PDF?",
        evidence=[EvidenceItem(id="1", text=cand_033.text)],
    )
    assert res_033.is_abstained is True
    assert res_033.abstention_reason == "insufficient_evidence"

    # eval-034 reasoning gate abstention
    res_034 = generator.generate_answer(
        query="What is the timeout in seconds for database search queries?",
        evidence=[EvidenceItem(id="1", text=cand_034.text)],
    )
    assert res_034.is_abstained is True
    assert res_034.abstention_reason == "insufficient_evidence"

    # End-to-end QuestionAnsweringService Tier 2 observable attribution
    retrieval_svc = MagicMock(spec=RetrievalService)
    retrieval_svc.retrieve.return_value = RetrievalResponse(
        query="What is the maximum number of pages allowed in an ingested PDF?",
        model_id="bge-small-en-v1.5",
        returned_count=1,
        results=[cand_033],
        is_rejected_by_gate=False,
        max_reranker_score=3.10,
        reranker_abstention_threshold=-3.0,
    )
    qa_svc = QuestionAnsweringService(
        retrieval_service=retrieval_svc,
        generation_provider=generator,
    )
    qa_resp = qa_svc.answer_question(
        query="What is the maximum number of pages allowed in an ingested PDF?",
        reranker_abstention_threshold=-3.0,
    )
    assert qa_resp.is_abstained is True
    assert qa_resp.abstention_tier == "tier_2_generator_gate"
    assert qa_resp.abstention_reason == "insufficient_evidence"


# ==============================================================================
# 5. Missing Reranker Scores Handled Safely
# ==============================================================================


def test_missing_reranker_scores_handled_safely() -> None:
    """Verify that candidates missing reranker_score are safely handled without silent fallback."""
    # Chunk with reranker_score = None (e.g., base RetrievedChunk)
    chunk_no_score = _make_candidate(reranker_score=None, score=0.95)

    # Gate safely returns (False, None): rejects candidate pool because no valid reranker score exists,
    # without falling back to chunk.score (which is 0.95)
    accepted, max_log = evaluate_coarse_abstention_gate([chunk_no_score], threshold=-3.0)
    assert accepted is False
    assert max_log is None

    # RetrievalService validation: threshold passed without rerank=True
    service = RetrievalService(db=MagicMock(), settings=Settings())
    with pytest.raises(InvalidScoreThresholdError, match="cannot be applied when reranking is disabled"):
        service.retrieve(query="test", rerank=False, reranker_abstention_threshold=-3.0)

    # EvaluationRunConfig validation: threshold passed without rerank=True
    with pytest.raises(InvalidEvaluationConfigError, match="reranker_abstention_threshold requires rerank=True"):
        EvaluationRunConfig(rerank=False, reranker_abstention_threshold=-3.0)


# ==============================================================================
# 6. Empty Candidate Pools Handled Safely
# ==============================================================================


def test_empty_candidate_pools_handled_safely() -> None:
    """Verify that empty candidate lists are safely handled with no exceptions."""
    is_accepted, max_logit = evaluate_coarse_abstention_gate([], threshold=-3.0)
    assert is_accepted is False
    assert max_logit is None

    # Gate disabled with empty candidates
    is_accepted_disabled, max_logit_disabled = evaluate_coarse_abstention_gate([], threshold=None)
    assert is_accepted_disabled is True
    assert max_logit_disabled is None

    # QA Service with zero retrieved chunks returns no_evidence_found
    retrieval_svc = MagicMock(spec=RetrievalService)
    retrieval_svc.retrieve.return_value = RetrievalResponse(
        query="Empty query",
        model_id="bge-small-en-v1.5",
        returned_count=0,
        results=[],
        is_rejected_by_gate=False,
        max_reranker_score=None,
    )
    qa_svc = QuestionAnsweringService(
        retrieval_service=retrieval_svc,
        generation_provider=DeterministicMockGenerator(),
    )
    qa_resp = qa_svc.answer_question(query="Empty query", reranker_abstention_threshold=-3.0)
    assert qa_resp.is_abstained is True
    assert qa_resp.abstention_tier == "tier_1_retrieval_gate"
    assert qa_resp.abstention_reason == "no_evidence_found"


# ==============================================================================
# 7. Exact Threshold Boundary Behavior
# ==============================================================================


def test_exact_threshold_boundary_behavior() -> None:
    """Verify consistent >= acceptance convention at the exact threshold boundary."""
    threshold = -3.0

    # Exactly equal: max_logit == -3.0 -> accepted
    c_exact = [_make_candidate(reranker_score=-3.0)]
    accepted, max_l = evaluate_coarse_abstention_gate(c_exact, threshold=threshold)
    assert accepted is True
    assert max_l == -3.0

    # Just below boundary: -3.000001 -> rejected
    c_below = [_make_candidate(reranker_score=-3.000001)]
    accepted_below, max_l_below = evaluate_coarse_abstention_gate(c_below, threshold=threshold)
    assert accepted_below is False
    assert max_l_below == -3.000001

    # Just above boundary: -2.999999 -> accepted
    c_above = [_make_candidate(reranker_score=-2.999999)]
    accepted_above, max_l_above = evaluate_coarse_abstention_gate(c_above, threshold=threshold)
    assert accepted_above is True
    assert max_l_above == -2.999999


# ==============================================================================
# 8. Fusion Alpha Remains Independent of Abstention Threshold
# ==============================================================================


def test_fusion_alpha_independent_of_abstention_threshold() -> None:
    """Verify that fusion_alpha governs ranking only and does not change gate decisions."""
    logit = -2.5
    raw_chunk = _make_candidate(reranker_score=logit, score=1.0, initial_rank=1)

    # Fusion at alpha = 0.25
    fused_025 = apply_score_fusion([raw_chunk], alpha=0.25)
    # Fusion at alpha = 0.35
    fused_035 = apply_score_fusion([raw_chunk], alpha=0.35)

    # Fused scores differ based on alpha
    sig = 1.0 / (1.0 + math.exp(-logit))
    expected_025 = (1.0 - 0.25) * 1.0 + 0.25 * sig
    expected_035 = (1.0 - 0.35) * 1.0 + 0.35 * sig
    assert math.isclose(fused_025[0].score, expected_025, abs_tol=1e-4)
    assert math.isclose(fused_035[0].score, expected_035, abs_tol=1e-4)
    assert fused_025[0].score != fused_035[0].score

    # Gate decision uses raw reranker_score only, regardless of alpha or fused score
    accepted_025, max_025 = evaluate_coarse_abstention_gate(fused_025, threshold=-3.0)
    accepted_035, max_035 = evaluate_coarse_abstention_gate(fused_035, threshold=-3.0)

    assert accepted_025 is True
    assert accepted_035 is True
    assert max_025 == logit
    assert max_035 == logit


# ==============================================================================
# 9. Fused Score is Never Used for Abstention
# ==============================================================================


def test_fused_score_is_never_used_for_abstention() -> None:
    """Verify that high fused scores never mask poor cross-encoder logits."""
    # Chunk with high fused score (0.750004) from RRF rank 1, but disastrous logit (-11.0)
    chunk = _make_candidate(
        score=0.750004,
        reranker_score=-11.0,
        initial_rank=1,
    )

    # If fused score was used, 0.750004 >= -3.0 would pass!
    # But coarse gate evaluates raw logit: -11.0 < -3.0 -> rejected!
    accepted, max_l = evaluate_coarse_abstention_gate([chunk], threshold=-3.0)
    assert accepted is False
    assert max_l == -11.0

    # Changing chunk.score (fused score) from 0.0 to 1.0 has ZERO effect on coarse gate
    chunk_high = _make_candidate(score=0.9999, reranker_score=-11.0)
    chunk_low = _make_candidate(score=0.0001, reranker_score=-11.0)

    acc_high, _ = evaluate_coarse_abstention_gate([chunk_high], threshold=-3.0)
    acc_low, _ = evaluate_coarse_abstention_gate([chunk_low], threshold=-3.0)
    assert acc_high is False
    assert acc_low is False


# ==============================================================================
# 10. Generator Abstention When Requested Fact is Missing (Tier 2)
# ==============================================================================


def test_generator_abstention_missing_fact_tier2() -> None:
    """Verify Tier 2 generator reasoning gate detects missing facts and abstains."""
    generator = DeterministicMockGenerator(reasoning_gate=True)

    # In-domain passage discussing upload size, but question asks for page limit
    evidence_missing_fact = [
        EvidenceItem(
            id="1",
            text="## 1. Storage and Ingestion EvidenceDesk supports documents up to 50MB in size.",
        )
    ]
    res_missing = generator.generate_answer(
        query="What is the maximum number of pages allowed in an ingested PDF?",
        evidence=evidence_missing_fact,
    )
    assert res_missing.is_abstained is True
    assert res_missing.abstention_reason == "insufficient_evidence"
    assert res_missing.cited_evidence_ids == []

    # Evidence that DOES contain the requested fact
    evidence_with_fact = [
        EvidenceItem(
            id="1",
            text="## 1. Storage and Ingestion EvidenceDesk supports documents up to 50MB in size.",
        )
    ]
    res_present = generator.generate_answer(
        query="What is the maximum upload size permitted for documents?",
        evidence=evidence_with_fact,
    )
    assert res_present.is_abstained is False
    assert res_present.abstention_reason is None
    assert res_present.cited_evidence_ids == ["1"]

    # When reasoning gate is disabled (default), generator preserves previous behavior
    generator_disabled = DeterministicMockGenerator(reasoning_gate=False)
    res_disabled = generator_disabled.generate_answer(
        query="What is the maximum number of pages allowed in an ingested PDF?",
        evidence=evidence_missing_fact,
    )
    assert res_disabled.is_abstained is False


# ==============================================================================
# 11. Citation and Claim Validation Failures (Tier 3)
# ==============================================================================


def test_citation_and_claim_validation_failures_tier3() -> None:
    """Verify Tier 3 post-generation grounding gate catches citation and claim errors."""
    cand = _make_candidate(
        text="The system retention period is 30 days.",
        reranker_score=2.0,
    )
    retrieval_svc = MagicMock(spec=RetrievalService)
    retrieval_svc.retrieve.return_value = RetrievalResponse(
        query="What is the retention period?",
        model_id="bge-small-en-v1.5",
        returned_count=1,
        results=[cand],
        is_rejected_by_gate=False,
        max_reranker_score=2.0,
    )

    # 1. Missing citations: Generator returns answer with empty citations
    mock_gen_no_citations = MagicMock(spec=DeterministicMockGenerator)
    mock_gen_no_citations.model_id = "mock-gen"
    mock_gen_no_citations.generate_answer.return_value = GenerationResult(
        answer="The retention period is 30 days.",
        cited_evidence_ids=[],
        is_abstained=False,
        abstention_reason=None,
        model_id="mock-gen",
    )
    qa_svc_1 = QuestionAnsweringService(
        retrieval_service=retrieval_svc,
        generation_provider=mock_gen_no_citations,
    )
    resp_1 = qa_svc_1.answer_question(query="What is the retention period?")
    assert resp_1.is_abstained is True
    assert resp_1.abstention_tier == "tier_3_grounding_gate"
    assert resp_1.abstention_reason == "missing_citations"

    # 2. Citation validation failed: Unknown citation ID
    mock_gen_bad_citation = MagicMock(spec=DeterministicMockGenerator)
    mock_gen_bad_citation.model_id = "mock-gen"
    mock_gen_bad_citation.generate_answer.return_value = GenerationResult(
        answer="The retention period is 30 days. [999]",
        cited_evidence_ids=["999"],
        is_abstained=False,
        abstention_reason=None,
        model_id="mock-gen",
    )
    qa_svc_2 = QuestionAnsweringService(
        retrieval_service=retrieval_svc,
        generation_provider=mock_gen_bad_citation,
    )
    resp_2 = qa_svc_2.answer_question(query="What is the retention period?")
    assert resp_2.is_abstained is True
    assert resp_2.abstention_tier == "tier_3_grounding_gate"
    assert resp_2.abstention_reason == "citation_validation_failed"

    # 3. Grounded happy path: Valid citation produces verified answer
    mock_gen_valid = MagicMock(spec=DeterministicMockGenerator)
    mock_gen_valid.model_id = "mock-gen"
    mock_gen_valid.generate_answer.return_value = GenerationResult(
        answer="According to evidence [1], the retention period is 30 days.",
        cited_evidence_ids=["1"],
        is_abstained=False,
        abstention_reason=None,
        model_id="mock-gen",
    )
    qa_svc_3 = QuestionAnsweringService(
        retrieval_service=retrieval_svc,
        generation_provider=mock_gen_valid,
    )
    resp_3 = qa_svc_3.answer_question(query="What is the retention period?")
    assert resp_3.is_abstained is False
    assert resp_3.abstention_tier is None
    assert len(resp_3.citations) == 1


# ==============================================================================
# 12. Backwards Compatibility with Existing Evaluation Configurations
# ==============================================================================


def test_backwards_compatibility_existing_configurations() -> None:
    """Verify that existing evaluation configs and reports without gating deserialize cleanly."""
    # Config without threshold
    config = EvaluationRunConfig(
        dataset_id="test-ds",
        split="dev",
        mode="retrieval_only",
        retrieval_strategy="hybrid_rrf",
        rerank=True,
        reranker_provider="mock",
        fusion_alpha=0.25,
    )
    assert config.reranker_abstention_threshold is None

    # Load existing report from data/evaluation_reports/
    reports = list(Path("data/evaluation_reports").glob("*.json"))
    assert len(reports) > 0

    for report_path in reports[:3]:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        assert "retrieval_report" in data
        assert "summary" in data
        # Check summary can be read without errors
        summary = data["summary"]
        assert "recall_at_1" in summary
        assert "mrr" in summary
