"""Question Answering (QA) orchestration service.

Coordinates semantic retrieval -> evidence context building -> generation -> citation validation.
Enforces that:
1. Zero retrieved evidence results in honest abstention without calling the LLM.
2. Generator abstentions are propagated cleanly.
3. Non-abstained responses with invalid, unknown, or malformed citations are rejected
   from being authoritative answers, returning safe abstentions with diagnostic details.
4. Non-abstained responses lacking citations are rejected with abstention reason 'missing_citations'.
5. Non-abstained responses containing unsupported citations are rejected
   with abstention reason 'unsupported_citations'.
6. Operational logs strictly omit user query text, prompts, chunk contents, and raw answers.
"""

from collections.abc import Sequence
import logging
import time
from typing import Any
import uuid

from app.core.config import Settings, get_settings
from app.core.metrics import metrics_registry
from app.generation.citation import CitationValidationResult, CitationValidator
from app.generation.context import ContextBuilder, EvidenceContext
from app.generation.exceptions import GenerationError, GenerationTimeoutError
from app.generation.interface import GenerationProvider, GenerationResult
from app.generation import get_generation_provider
from app.models.workspace import DEFAULT_WORKSPACE_ID
from app.schemas.qa import QACitation, QAResponse
from app.schemas.retrieval import RRFConfig, RetrievalStrategy
from app.services.exceptions import InvalidQueryError, RetrievalError
from app.services.retrieval import RetrievalService

logger = logging.getLogger(__name__)


_FINITE_ABSTENTION_REASONS: frozenset[str] = frozenset({
    "no_evidence_found",
    "insufficient_evidence",
    "citation_validation_failed",
    "missing_citations",
    "unsupported_citations",
    "none",
    "error",
})


class QuestionAnsweringService:
    """Orchestrates evidence retrieval, context construction, answer generation, and citation validation."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        generation_provider: GenerationProvider | None = None,
        context_builder: ContextBuilder | None = None,
        citation_validator: CitationValidator | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize the QuestionAnsweringService.

        Args:
            retrieval_service: RetrievalService for semantic vector similarity search.
            generation_provider: Optional generation provider protocol implementation.
                Defaults to configured application provider (e.g., DeterministicMockGenerator).
            context_builder: Optional ContextBuilder for evidence assembly.
            citation_validator: Optional CitationValidator for reference integrity checks.
            settings: Optional application settings instance.
        """
        self.retrieval_service = retrieval_service
        self.settings = settings or get_settings()
        self.generation_provider = generation_provider or get_generation_provider(self.settings)
        self.context_builder = context_builder or ContextBuilder()
        self.citation_validator = citation_validator or CitationValidator()

    def answer_question(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Sequence[uuid.UUID | str] | None = None,
        score_threshold: float | None = None,
        strategy: str | None = None,
        rerank: bool | None = None,
        rrf_config: Any | None = None,
        fusion_alpha: float | None = None,
        reranker_abstention_threshold: float | None = None,
        workspace_id: uuid.UUID = DEFAULT_WORKSPACE_ID,
    ) -> QAResponse:
        """Process a question by retrieving evidence, generating an answer, and verifying citations.

        Args:
            query: Natural language question to answer.
            top_k: Maximum candidate chunks to retrieve.
            document_ids: Optional document UUID filter.
            score_threshold: Optional cosine similarity score threshold (dense_only strategy only).
            strategy: Optional retrieval strategy ('dense_only', 'lexical_only', 'hybrid_rrf').
            rerank: Optional flag to enable cross-encoder candidate reranking.
            rrf_config: Optional RRF configuration override for hybrid rank fusion.
            fusion_alpha: Optional score fusion alpha parameter in [0.0, 1.0].
            reranker_abstention_threshold: Optional raw cross-encoder logit threshold for Tier 1 coarse rejection.

        Returns:
            QAResponse containing answer text, abstention status, resolved citations,
            and validation diagnostics.

        Raises:
            InvalidQueryError: If query is empty, whitespace-only, or too long.
            RetrievalError: If database search fails.
            GenerationError: If answer generation encounters an operational failure.
        """
        if workspace_id is None:
            raise InvalidQueryError("workspace_id is required for question answering.")

        if not isinstance(query, str):
            raise InvalidQueryError(f"Query must be a string, got {type(query).__name__}.")

        stripped_query = query.strip()
        if not stripped_query:
            raise InvalidQueryError("Query cannot be empty or whitespace-only.")

        if len(stripped_query) > 2000:
            raise InvalidQueryError(
                f"Query length ({len(stripped_query)}) exceeds maximum permitted limit of 2,000 characters."
            )

        qa_start = time.perf_counter()
        try:
            response = self._answer_impl(
                stripped_query=stripped_query,
                top_k=top_k,
                document_ids=document_ids,
                score_threshold=score_threshold,
                strategy=strategy,
                rerank=rerank,
                rrf_config=rrf_config,
                fusion_alpha=fusion_alpha,
                reranker_abstention_threshold=reranker_abstention_threshold,
                workspace_id=workspace_id,
            )
        except Exception:
            metrics_registry.rag_stage_duration_seconds.observe(
                max(0.0, time.perf_counter() - qa_start),
                stage="qa_total",
            )
            metrics_registry.qa_requests_total.inc(outcome="error", abstention_reason="error")
            raise

        metrics_registry.rag_stage_duration_seconds.observe(
            max(0.0, time.perf_counter() - qa_start),
            stage="qa_total",
        )
        outcome_lbl = "abstained" if response.is_abstained else "answered"
        raw_reason = (response.abstention_reason or "none") if response.is_abstained else "none"
        reason_lbl = raw_reason if raw_reason in _FINITE_ABSTENTION_REASONS else "other"
        metrics_registry.qa_requests_total.inc(outcome=outcome_lbl, abstention_reason=reason_lbl)
        return response

    def _answer_impl(
        self,
        *,
        stripped_query: str,
        top_k: int,
        document_ids: Sequence[uuid.UUID | str] | None,
        score_threshold: float | None,
        strategy: RetrievalStrategy | str | None,
        rerank: bool | None,
        rrf_config: RRFConfig | None,
        fusion_alpha: float | None,
        reranker_abstention_threshold: float | None,
        workspace_id: uuid.UUID,
    ) -> QAResponse:
        logger.info(
            "Starting QA orchestration: query_length=%d, top_k=%d, doc_filter_count=%d, score_threshold=%s, strategy=%s, rerank=%s",
            len(stripped_query),
            top_k,
            len(document_ids) if document_ids else 0,
            f"{score_threshold:.4f}" if score_threshold is not None else "None",
            strategy or "default",
            rerank if rerank is not None else "default",
        )

        # 1. Semantic Retrieval
        retrieval_start = time.perf_counter()
        retrieval_kwargs: dict[str, Any] = {
            "query": stripped_query,
            "top_k": top_k,
            "document_ids": document_ids,
            "score_threshold": score_threshold,
            "workspace_id": workspace_id,
        }
        if strategy is not None:
            retrieval_kwargs["strategy"] = strategy
        if rerank is not None:
            retrieval_kwargs["rerank"] = rerank
        if rrf_config is not None:
            retrieval_kwargs["rrf_config"] = rrf_config
        if fusion_alpha is not None:
            retrieval_kwargs["fusion_alpha"] = fusion_alpha
        if reranker_abstention_threshold is not None:
            retrieval_kwargs["reranker_abstention_threshold"] = reranker_abstention_threshold
        retrieval_res = self.retrieval_service.retrieve(**retrieval_kwargs)
        retrieval_duration = time.perf_counter() - retrieval_start
        chunks = retrieval_res.results
        # Release any read-only DB transaction/snapshot immediately before LLM generation
        try:
            self.retrieval_service.db.rollback()
        except Exception:
            pass
        metrics_registry.rag_retrieved_evidence_count.observe(float(len(chunks)))

        configured_threshold = (
            retrieval_res.reranker_abstention_threshold
            if retrieval_res.reranker_abstention_threshold is not None
            else reranker_abstention_threshold
        )
        gate_enabled = configured_threshold is not None

        logger.info(
            "Retrieval completed in %.3fs: candidate_chunks=%d, retrieval_model=%s",
            retrieval_duration,
            len(chunks),
            retrieval_res.model_id,
        )

        # 2. Honest Abstention on Zero Evidence or Tier 1 Coarse Gate Rejection
        # If coarse gate rejected or no chunks were retrieved, do not invoke the generator; return honest abstention.
        if not chunks:
            if getattr(retrieval_res, "is_rejected_by_gate", False):
                logger.info(
                    "Candidate pool rejected by Tier 1 retrieval coarse gate: threshold=%s, max_score=%s",
                    configured_threshold,
                    getattr(retrieval_res, "max_reranker_score", None),
                )
                return QAResponse(
                    query=stripped_query,
                    answer="I cannot answer this question because no supporting evidence was found.",
                    is_abstained=True,
                    abstention_reason="insufficient_evidence",
                    abstention_tier="tier_1_retrieval_gate",
                    has_citations=False,
                    is_valid_citations=True,
                    citations=[],
                    unknown_citations=[],
                    malformed_citations=[],
                    unsupported_citations=[],
                    retrieved_count=0,
                    model_id=self.generation_provider.model_id,
                    retrieval_model_id=retrieval_res.model_id,
                    reranker_abstention_threshold=configured_threshold,
                    coarse_gate_enabled=gate_enabled,
                )

            logger.info("Zero candidate chunks retrieved. Returning honest abstention without calling generator.")
            return QAResponse(
                query=stripped_query,
                answer="I cannot answer this question because no supporting evidence was found.",
                is_abstained=True,
                abstention_reason="no_evidence_found",
                abstention_tier="tier_1_retrieval_gate",
                has_citations=False,
                is_valid_citations=True,
                citations=[],
                unknown_citations=[],
                malformed_citations=[],
                unsupported_citations=[],
                retrieved_count=0,
                model_id=self.generation_provider.model_id,
                retrieval_model_id=retrieval_res.model_id,
                reranker_abstention_threshold=configured_threshold,
                coarse_gate_enabled=gate_enabled,
            )

        # 3. Context Construction
        prompt_start = time.perf_counter()
        context = self.context_builder.build_context(chunks)
        metrics_registry.rag_stage_duration_seconds.observe(
            max(0.0, time.perf_counter() - prompt_start),
            stage="prompt_build",
        )

        # 4. Generation
        gen_start = time.perf_counter()
        try:
            try:
                gen_result = self.generation_provider.generate_answer(
                    query=stripped_query,
                    evidence=context.evidence_items,
                    nonce=context.nonce,
                )
            except TypeError:
                gen_result = self.generation_provider.generate_answer(
                    query=stripped_query,
                    evidence=context.evidence_items,
                )
        except GenerationTimeoutError:
            metrics_registry.generation_failures_total.inc(reason="timeout")
            raise
        except Exception:
            metrics_registry.generation_failures_total.inc(reason="provider_error")
            raise
        gen_duration = time.perf_counter() - gen_start
        metrics_registry.rag_stage_duration_seconds.observe(max(0.0, gen_duration), stage="generate")

        logger.info(
            "Generation completed in %.3fs: model_id=%s, is_abstained=%s, reported_citations=%d",
            gen_duration,
            gen_result.model_id,
            gen_result.is_abstained,
            len(gen_result.cited_evidence_ids),
        )

        # 5. Handle Generator Model Abstention
        if gen_result.is_abstained:
            logger.info("Generator model abstained explicitly: reason=%s", gen_result.abstention_reason)
            return QAResponse(
                query=stripped_query,
                answer=gen_result.answer,
                is_abstained=True,
                abstention_reason=gen_result.abstention_reason,
                abstention_tier="tier_2_generator_gate",
                has_citations=False,
                is_valid_citations=True,
                citations=[],
                unknown_citations=[],
                malformed_citations=[],
                unsupported_citations=[],
                retrieved_count=len(chunks),
                model_id=gen_result.model_id,
                retrieval_model_id=retrieval_res.model_id,
                reranker_abstention_threshold=configured_threshold,
                coarse_gate_enabled=gate_enabled,
            )

        # 6. Citation Validation
        val_start = time.perf_counter()
        val_result = self.citation_validator.validate(target=gen_result, context=context)
        metrics_registry.rag_stage_duration_seconds.observe(
            max(0.0, time.perf_counter() - val_start),
            stage="citation_validate",
        )

        logger.info(
            "Citation validation complete: is_valid=%s, has_citations=%s, valid_count=%d, unknown_count=%d, malformed_count=%d, unsupported_count=%d",
            val_result.is_valid,
            val_result.has_citations,
            len(val_result.citations),
            len(val_result.unknown_citation_ids),
            len(val_result.malformed_citations),
            len(val_result.unsupported_citation_ids),
        )

        # 7. Reject Any Answer with Unknown, Fabricated, or Malformed Citations
        if not val_result.is_valid:
            logger.warning(
                "Citation validation failed: unknown_citations=%s, malformed_citations=%s. Rejecting authoritative answer.",
                val_result.unknown_citation_ids,
                val_result.malformed_citations,
            )
            return QAResponse(
                query=stripped_query,
                answer=(
                    "I cannot provide an authoritative answer because the generated response referenced "
                    "invalid or unverified citations."
                ),
                is_abstained=True,
                abstention_reason="citation_validation_failed",
                abstention_tier="tier_3_grounding_gate",
                has_citations=val_result.has_citations,
                is_valid_citations=False,
                citations=[],
                unknown_citations=val_result.unknown_citation_ids,
                malformed_citations=val_result.malformed_citations,
                unsupported_citations=val_result.unsupported_citation_ids,
                retrieved_count=len(chunks),
                model_id=gen_result.model_id,
                retrieval_model_id=retrieval_res.model_id,
                reranker_abstention_threshold=configured_threshold,
                coarse_gate_enabled=gate_enabled,
            )

        # 8. Reject Non-Abstained Responses Lacking Citations
        if not val_result.has_citations:
            logger.warning("Generated answer contained no supporting citations. Rejecting as ungrounded.")
            return QAResponse(
                query=stripped_query,
                answer="I cannot answer this question because the generated response did not cite supporting evidence.",
                is_abstained=True,
                abstention_reason="missing_citations",
                abstention_tier="tier_3_grounding_gate",
                has_citations=False,
                is_valid_citations=True,
                citations=[],
                unknown_citations=[],
                malformed_citations=[],
                unsupported_citations=[],
                retrieved_count=len(chunks),
                model_id=gen_result.model_id,
                retrieval_model_id=retrieval_res.model_id,
                reranker_abstention_threshold=configured_threshold,
                coarse_gate_enabled=gate_enabled,
            )

        # 8.5 Reject Answers Containing Any Unsupported Citations (Grounding Check)
        if val_result.has_citations and bool(val_result.unsupported_citation_ids):
            logger.warning(
                "One or more cited passages failed lexical grounding checks: unsupported_citations=%s. "
                "Rejecting as ungrounded answer.",
                val_result.unsupported_citation_ids,
            )
            return QAResponse(
                query=stripped_query,
                answer="I cannot provide an authoritative answer because the generated claims are not supported by the cited passages.",
                is_abstained=True,
                abstention_reason="unsupported_citations",
                abstention_tier="tier_3_grounding_gate",
                has_citations=True,
                is_valid_citations=True,
                citations=[],
                unknown_citations=[],
                malformed_citations=[],
                unsupported_citations=val_result.unsupported_citation_ids,
                retrieved_count=len(chunks),
                model_id=gen_result.model_id,
                retrieval_model_id=retrieval_res.model_id,
                reranker_abstention_threshold=configured_threshold,
                coarse_gate_enabled=gate_enabled,
            )

        # 9. Deliver Verified, Grounded Answer
        resolved_citations = [
            QACitation(
                marker=c.citation_marker,
                marker_id=c.marker_id,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                document_filename=c.document_filename,
                chunk_index=c.chunk_index,
                text=c.text,
                score=c.score,
                page_number=c.page_number,
                page_numbers=list(c.page_numbers),
                heading=c.heading,
            )
            for c in val_result.citations
        ]

        return QAResponse(
            query=stripped_query,
            answer=gen_result.answer,
            is_abstained=False,
            abstention_reason=None,
            abstention_tier=None,
            has_citations=True,
            is_valid_citations=True,
            citations=resolved_citations,
            unknown_citations=[],
            malformed_citations=[],
            unsupported_citations=val_result.unsupported_citation_ids,
            retrieved_count=len(chunks),
            model_id=gen_result.model_id,
            retrieval_model_id=retrieval_res.model_id,
            reranker_abstention_threshold=configured_threshold,
            coarse_gate_enabled=gate_enabled,
        )
