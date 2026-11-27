"""Pydantic schemas for semantic retrieval requests and responses."""

from enum import StrEnum
from typing import Any, Self
import uuid

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RetrievalStrategy(StrEnum):
    """Supported evidence retrieval strategies."""

    DENSE_ONLY = "dense_only"
    LEXICAL_ONLY = "lexical_only"
    HYBRID_RRF = "hybrid_rrf"


class RRFConfig(BaseModel):
    """Configuration for Reciprocal Rank Fusion (RRF).

    Formula:
        RRF(d) = sum_{r in {dense, lexical}} w_r / (k + rank_r(d))
    where rank_r(d) is the 1-based rank position of document d in list r.

    Attributes:
        k: Smoothing constant preventing high-ranked outliers from dominating (default: 60).
        dense_weight: Weight multiplier for dense ranking positions (default: 1.0).
        lexical_weight: Weight multiplier for lexical ranking positions (default: 1.0).
    """

    model_config = ConfigDict(frozen=True)

    k: int = Field(
        default=60,
        gt=0,
        description="RRF smoothing constant k (strictly positive integer, typically 60).",
    )
    dense_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight multiplier for dense retrieval ranks (non-negative float).",
    )
    lexical_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight multiplier for lexical retrieval ranks (non-negative float).",
    )

    @model_validator(mode="after")
    def validate_weights(self) -> Self:
        """Ensure at least one weight is strictly positive to prevent all-zero scores."""
        if self.dense_weight <= 0.0 and self.lexical_weight <= 0.0:
            raise ValueError(
                f"At least one of dense_weight ({self.dense_weight}) or lexical_weight "
                f"({self.lexical_weight}) must be strictly positive (> 0.0)."
            )
        return self


class RetrievedChunk(BaseModel):
    """Source passage evidence retrieved from vector similarity search."""

    model_config = ConfigDict(frozen=True)

    chunk_id: uuid.UUID = Field(description="UUID identifier of the retrieved chunk")
    document_id: uuid.UUID = Field(description="UUID identifier of the parent document")
    document_filename: str = Field(description="Original filename of the parent document")
    chunk_index: int = Field(description="Sequential zero-based index of the chunk within the document")
    text: str = Field(description="Exact extracted textual content of the chunk")
    score: float = Field(description="Relevance score (cosine similarity for dense, ts_rank_cd for lexical)")
    cosine_distance: float | None = Field(
        default=None,
        description="Raw cosine distance from pgvector <=> operator (dense only; None for lexical)",
    )
    page_number: int | None = Field(default=None, description="Primary 1-indexed page number if available")
    page_numbers: list[int] = Field(default_factory=list, description="List of page numbers spanned by the chunk")
    heading: str | None = Field(default=None, description="Enclosing heading if available")
    heading_level: int | None = Field(default=None, description="Heading level depth if available")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Format-specific structural metadata")
    model_id: str = Field(description="Canonical identifier of embedding model or retrieval engine")


class LexicalRetrievedChunk(RetrievedChunk):
    """Source passage evidence retrieved from PostgreSQL full-text lexical search.

    Score Semantics:
        The `score` field contains the raw PostgreSQL `ts_rank_cd` cover-density rank score
        (a non-negative float where higher values indicate higher term frequency and proximity).
        Lexical rank scores are NOT calibrated cosine similarities, are not bounded to [-1.0, 1.0],
        and cannot be interpreted as probabilities.
    """

    model_config = ConfigDict(frozen=True)

    score: float = Field(
        description="PostgreSQL ts_rank_cd cover-density ranking score (higher is more relevant; not a cosine similarity)",
    )
    cosine_distance: float | None = Field(
        default=None,
        description="Always None for lexical retrieval to distinguish from dense cosine similarity",
    )
    model_id: str = Field(
        default="postgresql-textsearch",
        description="System identifier indicating PostgreSQL full-text lexical retrieval",
    )
    rank: int = Field(
        default=1,
        ge=1,
        description="1-based ordinal rank among retrieved lexical candidates",
    )


class FusedRetrievedChunk(RetrievedChunk):
    """Candidate passage evidence produced by Reciprocal Rank Fusion (RRF).

    Score Semantics:
        The `score` field contains the Reciprocal Rank Fusion score:
            RRF(d) = (dense_weight / (k + dense_rank)) + (lexical_weight / (k + lexical_rank))
        where ranks are 1-based ordinal positions (1, 2, ...).
        With default k=60 and weights 1.0, RRF scores fall in (0.0, 2/61 ≈ 0.0328].
        RRF scores are purely ordinal rank aggregation values.
        THEY MUST NEVER BE TREATED AS COSINE SIMILARITY OR PROBABILITIES.

    Attributes:
        rrf_score: Exact reciprocal rank fusion score (equal to `score`).
        dense_rank: 1-based rank position in dense retrieval, or None if absent from dense list.
        lexical_rank: 1-based rank position in lexical retrieval, or None if absent from lexical list.
        dense_score: Original cosine similarity score from dense retrieval (if present).
        lexical_score: Original ts_rank_cd score from lexical retrieval (if present).
        cosine_distance: Original raw cosine distance from pgvector (None if only found in lexical).
    """

    model_config = ConfigDict(frozen=True)

    rrf_score: float = Field(
        description="Reciprocal Rank Fusion score; higher indicates stronger combined rank",
    )
    dense_rank: int | None = Field(
        default=None,
        ge=1,
        description="1-based rank in dense candidate list (None if absent)",
    )
    lexical_rank: int | None = Field(
        default=None,
        ge=1,
        description="1-based rank in lexical candidate list (None if absent)",
    )
    dense_score: float | None = Field(
        default=None,
        description="Original dense cosine similarity score",
    )
    lexical_score: float | None = Field(
        default=None,
        description="Original lexical ts_rank_cd cover-density score",
    )
    model_id: str = Field(
        default="hybrid-rrf",
        description="System identifier indicating hybrid RRF retrieval",
    )


class RerankedRetrievedChunk(RetrievedChunk):
    """Candidate passage evidence scored and re-ranked by a cross-encoder model.

    Score Semantics:
        The `score` field contains the cross-encoder relevance score (typically logits or sigmoid probability).
        Reranker scores are NOT cosine similarities, NOT PostgreSQL ts_rank_cd scores, and NOT RRF scores.
        THEY MUST NEVER BE COMPARED TO COSINE THRESHOLDS OR INTERPRETED AS VECTOR DISTANCES.

    Attributes:
        reranker_score: The relevance score assigned by the cross-encoder model (equal to `score`).
        reranker_rank: 1-based ordinal rank assigned after cross-encoder reranking (1, 2, ...).
        initial_score: The score the candidate held prior to reranking.
        initial_rank: The 1-based ordinal rank the candidate held prior to reranking.
        retrieval_strategy: The retrieval strategy that initially retrieved this candidate ('dense_only', 'lexical_only', 'hybrid_rrf').
        dense_score: Original cosine similarity score if candidate was in dense branch.
        lexical_score: Original lexical ts_rank_cd score if candidate was in lexical branch.
        rrf_score: Original RRF score if candidate was produced by hybrid fusion.
        cosine_distance: Raw cosine distance from pgvector if available (None for lexical).
    """

    model_config = ConfigDict(frozen=True)

    reranker_score: float = Field(
        description="Cross-encoder relevance score; higher indicates greater query-passage relevance",
    )
    reranker_rank: int = Field(
        ge=1,
        description="1-based ordinal rank among candidates after cross-encoder reranking",
    )
    initial_score: float = Field(
        description="Original relevance score before reranking",
    )
    initial_rank: int = Field(
        ge=1,
        description="1-based ordinal rank before reranking",
    )
    retrieval_strategy: str = Field(
        description="Retrieval strategy that initially produced the candidate ('dense_only', 'lexical_only', 'hybrid_rrf')",
    )
    dense_score: float | None = Field(
        default=None,
        description="Original dense cosine similarity score if candidate was in dense branch",
    )
    lexical_score: float | None = Field(
        default=None,
        description="Original lexical ts_rank_cd score if candidate was in lexical branch",
    )
    rrf_score: float | None = Field(
        default=None,
        description="Original RRF score if candidate was produced by hybrid fusion",
    )
    fused_score: float | None = Field(
        default=None,
        description="Combined linear score fusion value: (1 - alpha) * RRF_norm + alpha * sigmoid(reranker_logit)",
    )
    fusion_alpha: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Alpha weight parameter applied during score fusion, or None if fusion was disabled",
    )


class RetrievalRequest(BaseModel):
    """Request schema for semantic or hybrid retrieval."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1, max_length=2000, description="Natural language search query")
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum number of candidate chunks to retrieve")
    document_ids: list[uuid.UUID] | None = Field(default=None, description="Optional document UUID filter")
    score_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional minimum cosine similarity score threshold (dense_only strategy without reranking only)",
    )
    strategy: str | None = Field(
        default=None,
        description="Optional retrieval strategy override ('dense_only', 'lexical_only', 'hybrid_rrf'). Defaults to server configuration (dense_only).",
    )
    rerank: bool | None = Field(
        default=None,
        description="Optional opt-in flag to enable cross-encoder reranking. Defaults to server configuration (disabled).",
    )
    fusion_alpha: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional alpha in [0.0, 1.0] for linear score fusion combining normalized initial retrieval score with sigmoid cross-encoder score.",
    )
    reranker_abstention_threshold: float | None = Field(
        default=None,
        description="Optional raw cross-encoder logit threshold for coarse retrieval rejection. When set, candidates are rejected if max raw cross-encoder score < threshold.",
    )


class RetrievalResponse(BaseModel):
    """Result payload from semantic retrieval."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(description="Processed query string")
    model_id: str = Field(description="Canonical model identifier used for query embedding")
    returned_count: int = Field(description="Number of candidate chunks returned (len(results))")
    results: list[RetrievedChunk] = Field(description="Ranked candidate chunks ordered by cosine similarity")
    reranker_abstention_threshold: float | None = Field(
        default=None,
        description="Configured raw cross-encoder logit threshold for coarse rejection, or None if gate was disabled.",
    )
    is_rejected_by_gate: bool = Field(
        default=False,
        description="True if candidate pool was rejected by the Tier 1 coarse retrieval gate (max_logit < threshold).",
    )
    max_reranker_score: float | None = Field(
        default=None,
        description="Maximum raw cross-encoder logit evaluated across candidate chunks.",
    )


class LexicalRetrievalRequest(BaseModel):
    """Request schema for PostgreSQL full-text lexical search."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(max_length=2000, description="Lexical search query string")
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum number of candidate chunks to retrieve")
    document_ids: list[uuid.UUID] | None = Field(default=None, description="Optional document UUID filter")
    score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional minimum ts_rank_cd score threshold (must be non-negative)",
    )


class LexicalRetrievalResponse(BaseModel):
    """Result payload from PostgreSQL full-text lexical retrieval."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(description="Processed query string")
    model_id: str = Field(
        default="postgresql-textsearch",
        description="System identifier indicating lexical search engine",
    )
    returned_count: int = Field(description="Number of candidate chunks returned (len(results))")
    results: list[LexicalRetrievedChunk] = Field(
        description="Ranked candidate chunks ordered by ts_rank_cd lexical relevance",
    )
