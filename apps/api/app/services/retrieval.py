"""Semantic retrieval service for EvidenceDesk."""

from collections.abc import Sequence
import logging
import math
import time
from typing import Any
import uuid

from pydantic import BaseModel
import sqlalchemy as sa
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.sql.expression import BinaryExpression, ColumnElement

from app.core.config import Settings, get_settings
from app.core.metrics import metrics_registry
from app.embeddings import EmbeddingProvider, get_embedding_provider
from app.embeddings.exceptions import EmbeddingError
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.models.workspace import DEFAULT_WORKSPACE_ID
from app.reranking.interface import (
    RerankerProvider,
    evaluate_coarse_abstention_gate,
)
from app.schemas.retrieval import (
    FusedRetrievedChunk,
    RRFConfig,
    RerankedRetrievedChunk,
    RetrievalResponse,
    RetrievalStrategy,
    RetrievedChunk,
)
from app.services.exceptions import (
    InvalidQueryError,
    InvalidScoreThresholdError,
    InvalidTopKError,
    RerankerDisabledError,
    RerankerError,
    RetrievalError,
)
from app.services.fusion import reciprocal_rank_fusion
from app.services.lexical import LexicalRetrievalService

logger = logging.getLogger(__name__)


class CosineDistance(BinaryExpression):
    """Expression representing cosine distance between a vector column and a query vector.

    Compiles to native pgvector `<=>` operator on PostgreSQL:
        chunk_embeddings.embedding <=> :query_vector
    Compiles to `cosine_distance(chunk_embeddings.embedding, :query_vector)` on SQLite for fast unit testing.
    """

    inherit_cache = True

    def __init__(self, left: ColumnElement[Any], right: Any) -> None:
        right_clause = right if hasattr(right, "__clause_element__") else sa.literal(right)
        super().__init__(
            left,
            right_clause,
            sa.sql.operators.custom_op("<=>"),
            type_=sa.Float(),
        )


@compiles(CosineDistance, "postgresql")
def compile_cosine_distance_pg(element: CosineDistance, compiler: Any, **kw: Any) -> str:
    """Compile native pgvector <=> operator for PostgreSQL with explicit vector cast."""
    return f"{compiler.process(element.left, **kw)} <=> CAST({compiler.process(element.right, **kw)} AS vector)"


@compiles(CosineDistance, "sqlite")
def compile_cosine_distance_sqlite(element: CosineDistance, compiler: Any, **kw: Any) -> str:
    """Compile cosine_distance() user function for SQLite."""
    return f"cosine_distance({compiler.process(element.left, **kw)}, {compiler.process(element.right, **kw)})"


class RetrievalService:
    """Service providing evidence retrieval over ingested document chunks with strategy and reranking support."""

    def __init__(
        self,
        db: Session,
        provider: EmbeddingProvider | None = None,
        lexical_service: LexicalRetrievalService | None = None,
        reranker: RerankerProvider | None = None,
        settings: Settings | None = None,
        strategy: RetrievalStrategy | str = RetrievalStrategy.DENSE_ONLY,
        rrf_config: RRFConfig | None = None,
        reranker_enabled: bool | None = None,
        reranker_abstention_threshold: float | None = None,
    ) -> None:
        """Initialize RetrievalService with database session, provider, and strategy configuration.

        Args:
            db: Scoped SQLAlchemy database session.
            provider: Optional embedding provider instance; defaults to configured singleton.
            lexical_service: Optional LexicalRetrievalService for full-text search branch.
            reranker: Optional RerankerProvider instance for cross-encoder reranking.
            settings: Optional application settings.
            strategy: Default retrieval strategy ('dense_only', 'lexical_only', 'hybrid_rrf').
            rrf_config: Optional RRF configuration for hybrid rank fusion.
            reranker_enabled: Optional flag to enable reranking by default (defaults to settings.RERANKER_ENABLED).
            reranker_abstention_threshold: Optional default raw cross-encoder logit threshold for coarse rejection.
        """
        self.db = db
        self.settings = settings or get_settings()
        self.provider = provider or get_embedding_provider(self.settings)
        self.lexical_service = lexical_service
        self.reranker = reranker
        self.reranker_enabled = (
            reranker_enabled
            if reranker_enabled is not None
            else getattr(self.settings, "RERANKER_ENABLED", False)
        )
        self.reranker_abstention_threshold = (
            reranker_abstention_threshold
            if reranker_abstention_threshold is not None
            else getattr(self.settings, "RERANKER_ABSTENTION_THRESHOLD", None)
        )

        configured_strategy = getattr(self.settings, "RETRIEVAL_STRATEGY", RetrievalStrategy.DENSE_ONLY)
        self.strategy = (
            RetrievalStrategy(strategy)
            if strategy != RetrievalStrategy.DENSE_ONLY
            else RetrievalStrategy(configured_strategy)
        )
        self.rrf_config = rrf_config or RRFConfig(
            k=getattr(self.settings, "RRF_K", 60),
            dense_weight=getattr(self.settings, "RRF_DENSE_WEIGHT", 1.0),
            lexical_weight=getattr(self.settings, "RRF_LEXICAL_WEIGHT", 1.0),
        )

    def _get_lexical_service(self) -> LexicalRetrievalService:
        """Lazily initialize LexicalRetrievalService if not provided during construction."""
        if self.lexical_service is None:
            self.lexical_service = LexicalRetrievalService(db=self.db, settings=self.settings)
        return self.lexical_service

    def _get_reranker(self) -> RerankerProvider | None:
        """Lazily initialize RerankerProvider if not provided during construction."""
        if self.reranker is None:
            from app.reranking import get_reranker_provider

            self.reranker = get_reranker_provider(self.settings)
        return self.reranker

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Sequence[uuid.UUID | str] | None = None,
        score_threshold: float | None = None,
        strategy: RetrievalStrategy | str | None = None,
        rerank: bool | None = None,
        rrf_config: RRFConfig | None = None,
        fusion_alpha: float | None = None,
        reranker_abstention_threshold: float | None = None,
        workspace_id: uuid.UUID = DEFAULT_WORKSPACE_ID,
    ) -> RetrievalResponse:
        """Retrieve ranked document chunks using the selected retrieval strategy and optional reranking.

        Args:
            query: Natural language query string (1 to 2,000 characters).
            top_k: Maximum candidate chunks to return (1 to 50, defaults to 5).
            document_ids: Optional document UUIDs to scope retrieval to.
            score_threshold: Optional minimum cosine similarity score in [-1.0, 1.0] (dense_only without rerank only).
            strategy: Explicit strategy override ('dense_only', 'lexical_only', 'hybrid_rrf').
                Defaults to configured strategy (dense_only).
            rerank: Explicit opt-in flag to run cross-encoder reranking over retrieved candidates.
                Defaults to server configuration (disabled).
            rrf_config: Optional RRF configuration override for hybrid rank fusion.
                Defaults to configured self.rrf_config.
            fusion_alpha: Optional score fusion alpha override in [0.0, 1.0] combining normalized initial retrieval score with sigmoid cross-encoder score.
            reranker_abstention_threshold: Optional raw cross-encoder logit threshold for Tier 1 coarse retrieval rejection.
                When configured, candidate pool is rejected if max raw cross-encoder logit < threshold.

        Returns:
            RetrievalResponse containing the ranked list of candidate chunks.

        Raises:
            InvalidQueryError: If query is empty, whitespace-only, not a string, or > 2,000 characters.
            InvalidTopKError: If top_k is outside [1, 50] or not an integer.
            InvalidScoreThresholdError: If score_threshold is outside [-1.0, 1.0] or non-finite,
                or if score_threshold is supplied when strategy is hybrid_rrf, lexical_only, or rerank is enabled,
                or if reranker_abstention_threshold is supplied when reranking is disabled.
            RerankerDisabledError: If reranking is explicitly requested but no reranker provider is configured.
            RetrievalError: If query embedding, database search, or reranking fails.
            ValueError: If an item in document_ids cannot be parsed as a UUID or strategy is invalid or fusion_alpha is out of range.
        """
        if workspace_id is None:
            raise ValueError("workspace_id is required for retrieval.")

        if not isinstance(query, str):
            raise InvalidQueryError(f"Query must be a string, got {type(query).__name__}.")

        stripped_query = query.strip()
        if len(stripped_query) < 1:
            raise InvalidQueryError("Query cannot be empty or whitespace-only.")

        if len(stripped_query) > 2000:
            raise InvalidQueryError(
                f"Query length ({len(stripped_query)}) exceeds maximum permitted limit of 2,000 characters."
            )

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise InvalidTopKError(f"top_k must be an integer, got {type(top_k).__name__}.")

        if top_k < 1 or top_k > 50:
            raise InvalidTopKError(f"top_k ({top_k}) must be between 1 and 50.")

        if fusion_alpha is not None:
            if not isinstance(fusion_alpha, (int, float)) or isinstance(fusion_alpha, bool) or not (0.0 <= float(fusion_alpha) <= 1.0):
                raise ValueError(f"fusion_alpha must be a float between 0.0 and 1.0, got {fusion_alpha}.")

        query = stripped_query
        should_rerank = rerank if rerank is not None else self.reranker_enabled

        active_threshold = (
            reranker_abstention_threshold
            if reranker_abstention_threshold is not None
            else self.reranker_abstention_threshold
        )
        if active_threshold is not None:
            if (
                isinstance(active_threshold, bool)
                or not isinstance(active_threshold, (int, float))
                or not math.isfinite(active_threshold)
            ):
                raise ValueError(
                    f"reranker_abstention_threshold must be a finite float or int, got {active_threshold}."
                )
            if not should_rerank:
                raise InvalidScoreThresholdError(
                    "reranker_abstention_threshold is a cross-encoder logit threshold and cannot be applied "
                    "when reranking is disabled. Enable reranking or omit reranker_abstention_threshold."
                )

        if should_rerank:
            if score_threshold is not None:
                raise InvalidScoreThresholdError(
                    "score_threshold is a cosine similarity threshold and cannot be applied when reranking is enabled. "
                    "Omit score_threshold when using reranking."
                )

            reranker = self._get_reranker()
            if reranker is None:
                raise RerankerDisabledError(
                    "Reranking was requested, but no reranker provider is configured (RERANKER_PROVIDER='none'). "
                    "Reranking remains disabled. Configure a valid reranker provider or do not opt into reranking."
                )

            # Retrieve a bounded candidate pool for the reranker from the selected strategy
            max_candidates = getattr(self.settings, "RERANKER_MAX_CANDIDATES", 50)
            initial_k = min(max(top_k, getattr(self.settings, "RERANKER_TOP_N", 5), 20), max_candidates)

            base_res = self._retrieve_base_strategy(
                query=query,
                top_k=initial_k,
                document_ids=document_ids,
                score_threshold=None,
                strategy=strategy,
                rrf_config=rrf_config,
                workspace_id=workspace_id,
            )

            if not base_res.results:
                return RetrievalResponse(
                    query=base_res.query,
                    model_id=reranker.model_id,
                    returned_count=0,
                    results=[],
                    reranker_abstention_threshold=active_threshold,
                    is_rejected_by_gate=False,
                    max_reranker_score=None,
                )

            try:
                rerank_start = time.perf_counter()
                reranked_chunks = reranker.rerank(
                    query=base_res.query,
                    candidates=base_res.results,
                    top_n=top_k,
                    fusion_alpha=fusion_alpha,
                )
                metrics_registry.rag_stage_duration_seconds.observe(
                    max(0.0, time.perf_counter() - rerank_start),
                    stage="rerank",
                )
            except RerankerError:
                raise
            except Exception as exc:
                raise RetrievalError(f"Reranking inference failed: {exc}") from exc

            # Evaluate Tier 1 Retrieval Coarse Gate on raw cross-encoder logits
            gate_start = time.perf_counter()
            is_accepted, max_logit = evaluate_coarse_abstention_gate(
                candidates=reranked_chunks,
                threshold=active_threshold,
            )
            metrics_registry.rag_stage_duration_seconds.observe(
                max(0.0, time.perf_counter() - gate_start),
                stage="evidence_gate",
            )

            if not is_accepted:
                logger.info(
                    "Retrieval coarse gate rejected candidates: max_logit=%s < threshold=%s",
                    max_logit,
                    active_threshold,
                )
                return RetrievalResponse(
                    query=base_res.query,
                    model_id=reranker.model_id,
                    returned_count=0,
                    results=[],
                    reranker_abstention_threshold=active_threshold,
                    is_rejected_by_gate=True,
                    max_reranker_score=max_logit,
                )

            return RetrievalResponse(
                query=base_res.query,
                model_id=reranker.model_id,
                returned_count=len(reranked_chunks),
                results=list(reranked_chunks),
                reranker_abstention_threshold=active_threshold,
                is_rejected_by_gate=False,
                max_reranker_score=max_logit,
            )

        return self._retrieve_base_strategy(
            query=query,
            top_k=top_k,
            document_ids=document_ids,
            score_threshold=score_threshold,
            strategy=strategy,
            rrf_config=rrf_config,
            workspace_id=workspace_id,
        )

    def _retrieve_base_strategy(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Sequence[uuid.UUID | str] | None = None,
        score_threshold: float | None = None,
        strategy: RetrievalStrategy | str | None = None,
        rrf_config: RRFConfig | None = None,
        workspace_id: uuid.UUID = DEFAULT_WORKSPACE_ID,
    ) -> RetrievalResponse:
        """Internal dispatch for base retrieval strategies without reranking."""
        active_strategy = RetrievalStrategy(strategy) if strategy is not None else self.strategy

        if active_strategy == RetrievalStrategy.DENSE_ONLY:
            dense_start = time.perf_counter()
            dense_res = self._retrieve_dense(
                query=query,
                top_k=top_k,
                document_ids=document_ids,
                score_threshold=score_threshold,
                workspace_id=workspace_id,
            )
            metrics_registry.rag_stage_duration_seconds.observe(
                max(0.0, time.perf_counter() - dense_start),
                stage="dense_retrieve",
            )
            return dense_res

        if active_strategy == RetrievalStrategy.LEXICAL_ONLY:
            if score_threshold is not None:
                raise InvalidScoreThresholdError(
                    "score_threshold is a cosine similarity threshold and cannot be applied to lexical retrieval. "
                    "For lexical retrieval, omit score_threshold or use dense_only strategy."
                )
            if workspace_id is None:
                raise ValueError("workspace_id is required for retrieval.")

            if not isinstance(query, str):
                raise InvalidQueryError(f"Query must be a string, got {type(query).__name__}.")
            stripped_query = query.strip()
            if len(stripped_query) < 1:
                raise InvalidQueryError("Query cannot be empty or whitespace-only.")
            if len(stripped_query) > 2000:
                raise InvalidQueryError(
                    f"Query length ({len(stripped_query)}) exceeds maximum permitted limit of 2,000 characters."
                )
            if not isinstance(top_k, int) or isinstance(top_k, bool):
                raise InvalidTopKError(f"top_k must be an integer, got {type(top_k).__name__}.")
            if top_k < 1 or top_k > 50:
                raise InvalidTopKError(f"top_k ({top_k}) must be between 1 and 50.")

            lex_start = time.perf_counter()
            lex_res = self._get_lexical_service().retrieve(
                query=stripped_query,
                top_k=top_k,
                document_ids=document_ids,
                workspace_id=workspace_id,
            )
            metrics_registry.rag_stage_duration_seconds.observe(
                max(0.0, time.perf_counter() - lex_start),
                stage="lexical_retrieve",
            )
            return RetrievalResponse(
                query=stripped_query,
                model_id=lex_res.model_id,
                returned_count=lex_res.returned_count,
                results=list(lex_res.results),
            )

        if active_strategy == RetrievalStrategy.HYBRID_RRF:
            if score_threshold is not None:
                raise InvalidScoreThresholdError(
                    "score_threshold is a cosine similarity threshold and cannot be safely applied to fused RRF scores. "
                    "For hybrid retrieval, omit score_threshold or use dense_only strategy."
                )
            if workspace_id is None:
                raise ValueError("workspace_id is required for retrieval.")

            if not isinstance(query, str):
                raise InvalidQueryError(f"Query must be a string, got {type(query).__name__}.")
            stripped_query = query.strip()
            if len(stripped_query) < 1:
                raise InvalidQueryError("Query cannot be empty or whitespace-only.")
            if len(stripped_query) > 2000:
                raise InvalidQueryError(
                    f"Query length ({len(stripped_query)}) exceeds maximum permitted limit of 2,000 characters."
                )
            if not isinstance(top_k, int) or isinstance(top_k, bool):
                raise InvalidTopKError(f"top_k must be an integer, got {type(top_k).__name__}.")
            if top_k < 1 or top_k > 50:
                raise InvalidTopKError(f"top_k ({top_k}) must be between 1 and 50.")

            # Run dense retrieval branch with top_k
            dense_start = time.perf_counter()
            dense_res = self._retrieve_dense(
                query=stripped_query,
                top_k=top_k,
                document_ids=document_ids,
                score_threshold=None,
                workspace_id=workspace_id,
            )
            metrics_registry.rag_stage_duration_seconds.observe(
                max(0.0, time.perf_counter() - dense_start),
                stage="dense_retrieve",
            )

            # Run lexical retrieval branch with top_k
            lex_start = time.perf_counter()
            lex_res = self._get_lexical_service().retrieve(
                query=stripped_query,
                top_k=top_k,
                document_ids=document_ids,
                workspace_id=workspace_id,
            )
            metrics_registry.rag_stage_duration_seconds.observe(
                max(0.0, time.perf_counter() - lex_start),
                stage="lexical_retrieve",
            )

            # Perform Reciprocal Rank Fusion
            fuse_start = time.perf_counter()
            active_rrf_config = rrf_config or self.rrf_config
            fused_results = reciprocal_rank_fusion(
                dense_candidates=dense_res.results,
                lexical_candidates=lex_res.results,
                config=active_rrf_config,
                top_k=top_k,
            )
            metrics_registry.rag_stage_duration_seconds.observe(
                max(0.0, time.perf_counter() - fuse_start),
                stage="hybrid_fuse",
            )

            return RetrievalResponse(
                query=stripped_query,
                model_id="hybrid-rrf",
                returned_count=len(fused_results),
                results=list(fused_results),
            )

        raise ValueError(f"Unknown retrieval strategy '{active_strategy}'.")

    def _retrieve_dense(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Sequence[uuid.UUID | str] | None = None,
        score_threshold: float | None = None,
        workspace_id: uuid.UUID = DEFAULT_WORKSPACE_ID,
    ) -> RetrievalResponse:
        """Internal execution of dense vector similarity search."""
        # Validate query
        if workspace_id is None:
            raise ValueError("workspace_id is required for retrieval.")

        if not isinstance(query, str):
            raise InvalidQueryError(f"Query must be a string, got {type(query).__name__}.")

        stripped_query = query.strip()
        if len(stripped_query) < 1:
            raise InvalidQueryError("Query cannot be empty or whitespace-only.")

        if len(stripped_query) > 2000:
            raise InvalidQueryError(
                f"Query length ({len(stripped_query)}) exceeds maximum permitted limit of 2,000 characters."
            )

        # Validate top_k (reject bool because bool subclasses int)
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise InvalidTopKError(f"top_k must be an integer, got {type(top_k).__name__}.")

        if top_k < 1 or top_k > 50:
            raise InvalidTopKError(f"top_k ({top_k}) must be between 1 and 50.")

        # Validate score_threshold
        if score_threshold is not None:
            if not isinstance(score_threshold, (int, float)) or isinstance(score_threshold, bool):
                raise InvalidScoreThresholdError(
                    f"score_threshold must be a float or int, got {type(score_threshold).__name__}."
                )
            if not math.isfinite(score_threshold) or score_threshold < -1.0 or score_threshold > 1.0:
                raise InvalidScoreThresholdError(
                    f"score_threshold ({score_threshold}) must be a finite number between -1.0 and 1.0."
                )

        # Validate and normalize document_ids
        normalized_doc_ids: list[uuid.UUID] | None = None
        if document_ids is not None:
            normalized_doc_ids = []
            for item in document_ids:
                if isinstance(item, uuid.UUID):
                    normalized_doc_ids.append(item)
                else:
                    try:
                        normalized_doc_ids.append(uuid.UUID(str(item)))
                    except (ValueError, TypeError) as err:
                        raise ValueError(f"Invalid document UUID '{item}': {err}") from err

        # Generate query vector in memory
        try:
            query_vector = self.provider.embed_query(stripped_query)
        except EmbeddingError as emb_err:
            logger.error("Embedding generation failed for query: %s", emb_err)
            raise RetrievalError(f"Failed to generate query embedding: {emb_err}") from emb_err
        except Exception as generic_err:
            logger.error("Unexpected error during query embedding: %s", generic_err)
            raise RetrievalError(f"Unexpected query embedding failure: {generic_err}") from generic_err

        active_model_id = self.provider.model_id
        active_dimension = self.provider.dimension

        if len(query_vector) != active_dimension:
            raise RetrievalError(
                f"Query vector dimensionality ({len(query_vector)}) does not match provider dimension ({active_dimension})."
            )

        # Build single SQL query with joins and filtering
        dist_expr = CosineDistance(ChunkEmbedding.embedding, query_vector).label("distance")

        stmt = (
            sa.select(
                Chunk,
                Document.original_filename,
                dist_expr,
                ChunkEmbedding.model_id,
            )
            .join(Chunk, ChunkEmbedding.chunk_id == Chunk.id)
            .join(Document, ChunkEmbedding.document_id == Document.id)
            .where(
                Document.status == DocumentStatus.READY,
                Document.workspace_id == workspace_id,
                Chunk.workspace_id == workspace_id,
                ChunkEmbedding.workspace_id == workspace_id,
                ChunkEmbedding.model_id == active_model_id,
                ChunkEmbedding.dimension == active_dimension,
            )
        )

        if normalized_doc_ids is not None:
            stmt = stmt.where(Document.id.in_(normalized_doc_ids))

        if score_threshold is not None:
            # score = 1.0 - distance >= score_threshold  <=>  distance <= 1.0 - score_threshold
            max_distance = 1.0 - float(score_threshold)
            stmt = stmt.where(dist_expr <= max_distance)

        # Deterministic ranking: primary cosine distance ASC, secondary document_id and chunk_index ASC
        stmt = stmt.order_by(
            dist_expr.asc(),
            Chunk.document_id.asc(),
            Chunk.chunk_index.asc(),
        ).limit(top_k)

        try:
            rows = self.db.execute(stmt).all()
        except Exception as db_err:
            logger.error("Database query execution failed during retrieval: %s", db_err)
            raise RetrievalError(f"Database query failed during semantic retrieval: {db_err}") from db_err

        results: list[RetrievedChunk] = []
        for chunk, original_filename, distance, emb_model_id in rows:
            distance_val = float(distance)
            score_val = 1.0 - distance_val
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    document_filename=original_filename,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=score_val,
                    cosine_distance=distance_val,
                    page_number=chunk.page_number,
                    page_numbers=chunk.page_numbers or [],
                    heading=chunk.heading,
                    heading_level=chunk.heading_level,
                    metadata=chunk.metadata_ or {},
                    model_id=emb_model_id,
                )
            )

        return RetrievalResponse(
            query=stripped_query,
            model_id=active_model_id,
            returned_count=len(results),
            results=results,
        )
