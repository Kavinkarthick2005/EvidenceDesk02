"""Cross-encoder reranking provider using sentence-transformers."""

from collections.abc import Sequence
import logging
from typing import Any

from app.reranking.exceptions import (
    RerankerCandidateLimitError,
    RerankerConfigurationError,
    RerankerInferenceError,
)
from app.reranking.interface import RerankerConfig, RerankerProvider, sort_reranked_candidates
from app.schemas.retrieval import (
    FusedRetrievedChunk,
    LexicalRetrievedChunk,
    RerankedRetrievedChunk,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)


class SentenceTransformersCrossEncoderProvider(RerankerProvider):
    """Production cross-encoder reranker wrapping sentence_transformers.CrossEncoder.

    Lazily imports sentence_transformers so applications that do not enable
    reranking do not incur heavyweight dependencies or initialization overhead.
    """

    def __init__(
        self,
        config: RerankerConfig | None = None,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        """Initialize SentenceTransformersCrossEncoderProvider.

        Args:
            config: Optional RerankerConfig instance.
            model_name: Optional model identifier override.
            device: Optional torch device string ('cpu', 'cuda', etc.).
        """
        self.config = config or RerankerConfig()
        self._model_name = model_name or self.config.model_name
        self._device = device
        self._model: Any = None

    @property
    def model_id(self) -> str:
        """Canonical model identifier."""
        return self._model_name

    def _load_model(self) -> Any:
        """Lazily load CrossEncoder model instance."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder  # lazy import
            except ImportError as err:
                raise RerankerConfigurationError(
                    "sentence_transformers package is required for SentenceTransformersCrossEncoderProvider. "
                    "Install it or configure a different reranker provider."
                ) from err

            logger.info("Loading cross-encoder model: %s", self._model_name)
            try:
                self._model = CrossEncoder(self._model_name, device=self._device)
            except Exception as err:
                raise RerankerInferenceError(
                    f"Failed to load cross-encoder model '{self._model_name}': {err}"
                ) from err
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_n: int | None = None,
        fusion_alpha: float | None = None,
    ) -> list[RerankedRetrievedChunk]:
        """Rerank candidates using cross-encoder pair scoring with optional score fusion.

        Args:
            query: Query string.
            candidates: Sequence of retrieved candidate chunks.
            top_n: Maximum candidates to return.
            fusion_alpha: Optional score fusion alpha parameter override in [0.0, 1.0].

        Returns:
            List of RerankedRetrievedChunk ordered by reranker_score or fused_score DESC.

        Raises:
            RerankerCandidateLimitError: If len(candidates) > max_candidates.
            RerankerInferenceError: If model scoring fails.
        """
        if not candidates:
            return []

        if len(candidates) > self.config.max_candidates:
            raise RerankerCandidateLimitError(
                f"Candidate count ({len(candidates)}) exceeds maximum permissible "
                f"reranking limit of {self.config.max_candidates}."
            )

        target_top_n = top_n if top_n is not None else self.config.top_n
        model = self._load_model()

        # Prepare (query, passage) sentence pairs
        sentence_pairs = [[query, c.text] for c in candidates]

        try:
            raw_scores = model.predict(
                sentence_pairs,
                batch_size=self.config.batch_size,
                show_progress_bar=False,
            )
        except Exception as err:
            logger.error("Cross-encoder inference failed: %s", err, exc_info=True)
            raise RerankerInferenceError(f"Cross-encoder inference failed: {err}") from err

        reranked_items: list[RerankedRetrievedChunk] = []
        for initial_rank, (candidate, score_val) in enumerate(zip(candidates, raw_scores, strict=True), start=1):
            reranker_score = float(score_val)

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

            item = RerankedRetrievedChunk(
                chunk_id=candidate.chunk_id,
                document_id=candidate.document_id,
                document_filename=candidate.document_filename,
                chunk_index=candidate.chunk_index,
                text=candidate.text,
                score=reranker_score,
                reranker_score=reranker_score,
                reranker_rank=initial_rank,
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

        active_alpha = fusion_alpha if fusion_alpha is not None else self.config.fusion_alpha
        sorted_items = sort_reranked_candidates(reranked_items, fusion_alpha=active_alpha)

        final_results: list[RerankedRetrievedChunk] = []
        for new_rank, item in enumerate(sorted_items, start=1):
            final_results.append(item.model_copy(update={"reranker_rank": new_rank}))

        if target_top_n is not None and target_top_n > 0:
            return final_results[:target_top_n]

        return final_results
