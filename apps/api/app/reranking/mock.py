"""Deterministic mock reranker for offline unit and integration tests."""

from collections.abc import Sequence
import logging
import re
from typing import Any
import uuid

from app.reranking.exceptions import RerankerCandidateLimitError
from app.reranking.interface import RerankerConfig, RerankerProvider, sort_reranked_candidates
from app.schemas.retrieval import (
    FusedRetrievedChunk,
    LexicalRetrievedChunk,
    RerankedRetrievedChunk,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)


class DeterministicMockReranker(RerankerProvider):
    """Deterministic, offline fake cross-encoder for unit testing and CI.

    Produces predictable relevance scores using query-passage keyword overlap
    and optional explicit score injections without downloading external weights.
    """

    def __init__(
        self,
        config: RerankerConfig | None = None,
        score_map: dict[uuid.UUID, float] | None = None,
        model_id: str = "mock-reranker-v1",
    ) -> None:
        """Initialize mock reranker.

        Args:
            config: Optional RerankerConfig.
            score_map: Optional mapping of chunk_id -> explicit reranker score.
            model_id: Identifier reported by this mock.
        """
        self.config = config or RerankerConfig()
        self.score_map = dict(score_map) if score_map else {}
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        """Canonical identifier of the mock reranker."""
        return self._model_id

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_n: int | None = None,
        fusion_alpha: float | None = None,
    ) -> list[RerankedRetrievedChunk]:
        """Rerank candidates using keyword overlap and deterministic tie-breaking.

        Args:
            query: Search query string.
            candidates: Sequence of retrieved candidate chunks.
            top_n: Maximum candidates to return.
            fusion_alpha: Optional score fusion alpha parameter override in [0.0, 1.0].

        Returns:
            List of RerankedRetrievedChunk instances ordered by reranker_score or fused_score DESC.

        Raises:
            RerankerCandidateLimitError: If candidate count exceeds max_candidates.
        """
        if not candidates:
            return []

        if len(candidates) > self.config.max_candidates:
            raise RerankerCandidateLimitError(
                f"Candidate count ({len(candidates)}) exceeds maximum permissible "
                f"reranking limit of {self.config.max_candidates}."
            )

        target_top_n = top_n if top_n is not None else self.config.top_n
        query_terms = set(re.findall(r"\w+", query.lower()))

        reranked_items: list[RerankedRetrievedChunk] = []

        for initial_rank, candidate in enumerate(candidates, start=1):
            cid = candidate.chunk_id

            # Determine retrieval strategy provenance
            if isinstance(candidate, FusedRetrievedChunk):
                strategy = "hybrid_rrf"
                dense_score = candidate.dense_score
                lexical_score = candidate.lexical_score
                rrf_score = candidate.rrf_score
            elif isinstance(candidate, LexicalRetrievedChunk):
                strategy = "lexical_only"
                dense_score = None
                lexical_score = candidate.score
                rrf_score = None
            else:
                strategy = "dense_only"
                dense_score = candidate.score
                lexical_score = None
                rrf_score = None

            # Calculate deterministic score
            if cid in self.score_map:
                reranker_score = float(self.score_map[cid])
            else:
                candidate_terms = set(re.findall(r"\w+", candidate.text.lower()))
                overlap = len(query_terms & candidate_terms) / max(1, len(query_terms))
                # Normalized base score + initial rank inverse tie-bias
                base_score = float(candidate.score) if candidate.score is not None else 0.0
                clamped_base = min(1.0, max(0.0, base_score))
                reranker_score = round(0.7 * overlap + 0.2 * clamped_base + 0.1 / float(initial_rank), 6)

            item = RerankedRetrievedChunk(
                chunk_id=candidate.chunk_id,
                document_id=candidate.document_id,
                document_filename=candidate.document_filename,
                chunk_index=candidate.chunk_index,
                text=candidate.text,
                score=reranker_score,
                reranker_score=reranker_score,
                reranker_rank=initial_rank,  # temporary, updated after sorting
                initial_score=float(candidate.score),
                initial_rank=initial_rank,
                retrieval_strategy=strategy,
                dense_score=dense_score,
                lexical_score=lexical_score,
                rrf_score=rrf_score,
                cosine_distance=candidate.cosine_distance,
                page_number=candidate.page_number,
                page_numbers=list(candidate.page_numbers),
                heading=candidate.heading,
                heading_level=candidate.heading_level,
                metadata=dict(candidate.metadata),
                model_id=self.model_id,
            )
            reranked_items.append(item)

        # Deterministic sorting with optional score fusion
        active_alpha = fusion_alpha if fusion_alpha is not None else self.config.fusion_alpha
        sorted_items = sort_reranked_candidates(reranked_items, fusion_alpha=active_alpha)

        # Reassign 1-based reranker ranks
        final_results: list[RerankedRetrievedChunk] = []
        for new_rank, item in enumerate(sorted_items, start=1):
            updated_item = item.model_copy(update={"reranker_rank": new_rank})
            final_results.append(updated_item)

        if target_top_n is not None and target_top_n > 0:
            return final_results[:target_top_n]

        return final_results
