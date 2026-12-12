"""PostgreSQL full-text lexical retrieval service for EvidenceDesk.

Coordinates keyword search over document chunks using native PostgreSQL tsvector
and ts_rank_cd cover density ranking, while isolating dialect-specific constructs
so unit tests remain fully functional and deterministic across test engines (e.g. SQLite).
"""

from collections.abc import Sequence
import logging
import math
import re
from typing import Any
import uuid

import sqlalchemy as sa
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.sql.expression import BinaryExpression, ColumnElement, FunctionElement

from app.core.config import Settings, get_settings
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.workspace import DEFAULT_WORKSPACE_ID
from app.schemas.retrieval import LexicalRetrievalResponse, LexicalRetrievedChunk
from app.services.exceptions import (
    InvalidQueryError,
    InvalidScoreThresholdError,
    InvalidTopKError,
    RetrievalError,
)

logger = logging.getLogger(__name__)


# ==============================================================================
# Dialect-Isolated Expression Constructs
# ==============================================================================


class TsMatch(BinaryExpression):
    """Expression representing full-text matching (@@) between tsvector and tsquery.

    Compiles to native `chunks.tsv @@ websearch_to_tsquery('english', :query)` on PostgreSQL.
    Compiles to `sqlite_ts_match(chunks.text, :query)` on SQLite for fast offline unit testing.
    """

    inherit_cache = True

    def __init__(self, left: ColumnElement[Any], query_str: str) -> None:
        super().__init__(
            left,
            sa.literal(query_str),
            sa.sql.operators.custom_op("@@"),
            type_=sa.Boolean(),
        )


@compiles(TsMatch, "postgresql")
def compile_ts_match_pg(element: TsMatch, compiler: Any, **kw: Any) -> str:
    """Compile native PostgreSQL websearch full-text match expression."""
    right = compiler.process(element.right, **kw)
    return f"chunks.tsv @@ websearch_to_tsquery('english', {right})"


@compiles(TsMatch, "sqlite")
def compile_ts_match_sqlite(element: TsMatch, compiler: Any, **kw: Any) -> str:
    """Compile user-defined match function for SQLite offline tests."""
    right = compiler.process(element.right, **kw)
    return f"sqlite_ts_match(chunks.text, {right})"


class TsRank(FunctionElement):
    """Expression representing cover-density full-text ranking (ts_rank_cd).

    Compiles to `ts_rank_cd(chunks.tsv, websearch_to_tsquery('english', :query))` on PostgreSQL.
    Compiles to `sqlite_ts_rank(chunks.text, :query)` on SQLite for fast offline unit testing.
    """

    inherit_cache = True

    def __init__(self, tsv_col: ColumnElement[Any], query_str: str) -> None:
        super().__init__(tsv_col, sa.literal(query_str))


@compiles(TsRank, "postgresql")
def compile_ts_rank_pg(element: TsRank, compiler: Any, **kw: Any) -> str:
    """Compile native PostgreSQL ts_rank_cd expression."""
    query = compiler.process(element.clauses.clauses[1], **kw)
    return f"ts_rank_cd(chunks.tsv, websearch_to_tsquery('english', {query}))"


@compiles(TsRank, "sqlite")
def compile_ts_rank_sqlite(element: TsRank, compiler: Any, **kw: Any) -> str:
    """Compile user-defined ranking function for SQLite offline tests."""
    query = compiler.process(element.clauses.clauses[1], **kw)
    return f"sqlite_ts_rank(chunks.text, {query})"


def register_sqlite_fulltext_functions(conn: Any) -> None:
    """Register sqlite_ts_match and sqlite_ts_rank on SQLite connection for offline testing."""
    def sqlite_match(text: str | None, query: str | None) -> bool:
        if not text or not query:
            return False
        terms = [t.lower() for t in re.findall(r"\w+", query)]
        if not terms:
            return False
        text_lower = text.lower()
        return any(term in text_lower for term in terms)

    def sqlite_rank(text: str | None, query: str | None) -> float:
        if not text or not query:
            return 0.0
        terms = [t.lower() for t in re.findall(r"\w+", query)]
        if not terms:
            return 0.0
        text_lower = text.lower()
        words = re.findall(r"\w+", text_lower)
        if not words:
            return 0.0
        hits = sum(text_lower.count(term) for term in terms)
        return round(float(hits) / float(len(words)), 6)

    conn.create_function("sqlite_ts_match", 2, sqlite_match)
    conn.create_function("sqlite_ts_rank", 2, sqlite_rank)


# ==============================================================================
# Lexical Retrieval Service
# ==============================================================================


class LexicalRetrievalService:
    """Service providing PostgreSQL full-text lexical search over ingested chunks."""

    def __init__(
        self,
        db: Session,
        settings: Settings | None = None,
        model_id: str = "postgresql-textsearch",
    ) -> None:
        """Initialize LexicalRetrievalService with database session and configuration.

        Args:
            db: Scoped SQLAlchemy database session.
            settings: Optional application settings.
            model_id: Identifier representing the lexical search engine.
        """
        self.db = db
        self.settings = settings or get_settings()
        self.model_id = model_id

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Sequence[uuid.UUID | str] | None = None,
        score_threshold: float | None = None,
        workspace_id: uuid.UUID = DEFAULT_WORKSPACE_ID,
    ) -> LexicalRetrievalResponse:
        """Retrieve ranked document chunks matching the lexical search query.

        Args:
            query: Natural language or keyword query string (up to 2,000 characters).
            top_k: Maximum candidate chunks to retrieve (1 to 50, defaults to 5).
            document_ids: Optional document UUIDs to scope search to.
            score_threshold: Optional minimum ts_rank_cd score threshold (must be >= 0.0).

        Returns:
            LexicalRetrievalResponse containing ordered LexicalRetrievedChunk candidates.

        Raises:
            InvalidQueryError: If query is not a string or exceeds 2,000 characters.
            InvalidTopKError: If top_k is outside [1, 50] or not an integer.
            InvalidScoreThresholdError: If score_threshold is negative or non-finite.
            RetrievalError: If database query execution fails.
            ValueError: If an item in document_ids cannot be parsed as a UUID.
        """
        if workspace_id is None:
            raise ValueError("workspace_id is required for lexical retrieval.")

        # 1. Validate query
        if not isinstance(query, str):
            raise InvalidQueryError(f"Query must be a string, got {type(query).__name__}.")

        stripped_query = query.strip()
        if len(stripped_query) > 2000:
            raise InvalidQueryError(
                f"Query length ({len(stripped_query)}) exceeds maximum permitted limit of 2,000 characters."
            )

        # 2. Check for empty or non-lexemic query (empty string, whitespace, or punctuation-only)
        has_lexemes = any(c.isalnum() for c in stripped_query)
        if len(stripped_query) == 0 or not has_lexemes:
            logger.debug(
                "Lexical query '%s' produces no searchable lexemes; returning empty result set.",
                query,
            )
            return LexicalRetrievalResponse(
                query=stripped_query,
                model_id=self.model_id,
                returned_count=0,
                results=[],
            )

        # 3. Validate top_k (reject bool because bool is a subclass of int)
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise InvalidTopKError(f"top_k must be an integer, got {type(top_k).__name__}.")

        if top_k < 1 or top_k > 50:
            raise InvalidTopKError(f"top_k ({top_k}) must be between 1 and 50.")

        # 4. Validate score_threshold
        if score_threshold is not None:
            if not isinstance(score_threshold, (int, float)) or isinstance(score_threshold, bool):
                raise InvalidScoreThresholdError(
                    f"score_threshold must be a float or int, got {type(score_threshold).__name__}."
                )
            if not math.isfinite(score_threshold) or score_threshold < 0.0:
                raise InvalidScoreThresholdError(
                    f"score_threshold ({score_threshold}) must be a finite number >= 0.0."
                )

        # 5. Validate and normalize document_ids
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

        # 6. Build SQL query with full-text matching and ranking expressions
        rank_expr = TsRank(Chunk.id, stripped_query).label("rank")
        match_expr = TsMatch(Chunk.id, stripped_query)

        stmt = (
            sa.select(
                Chunk,
                Document.original_filename,
                rank_expr,
            )
            .join(Document, Chunk.document_id == Document.id)
            .where(
                Document.status == DocumentStatus.READY,
                Document.workspace_id == workspace_id,
                Chunk.workspace_id == workspace_id,
                match_expr,
            )
        )

        if normalized_doc_ids is not None:
            stmt = stmt.where(Document.id.in_(normalized_doc_ids))

        if score_threshold is not None:
            stmt = stmt.where(rank_expr >= float(score_threshold))

        # Deterministic ordering:
        # 1. Relevance rank DESC (most relevant first)
        # 2. Document UUID ASC (deterministic document tie-break)
        # 3. Chunk index ASC (deterministic chunk sequence tie-break)
        stmt = stmt.order_by(
            rank_expr.desc(),
            Chunk.document_id.asc(),
            Chunk.chunk_index.asc(),
        ).limit(top_k)

        try:
            rows = self.db.execute(stmt).all()
        except Exception as db_err:
            logger.error("Database query execution failed during lexical retrieval: %s", db_err)
            raise RetrievalError(f"Database query failed during lexical retrieval: {db_err}") from db_err

        # 7. Construct structured results with explicit score semantics
        results: list[LexicalRetrievedChunk] = []
        for idx, (chunk, original_filename, rank_val) in enumerate(rows, start=1):
            score_float = float(rank_val) if rank_val is not None else 0.0
            results.append(
                LexicalRetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    document_filename=original_filename,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=score_float,
                    cosine_distance=None,
                    model_id=self.model_id,
                    rank=idx,
                    page_number=chunk.page_number,
                    page_numbers=chunk.page_numbers or [],
                    heading=chunk.heading,
                    heading_level=chunk.heading_level,
                    metadata=chunk.metadata_ or {},
                )
            )

        return LexicalRetrievalResponse(
            query=stripped_query,
            model_id=self.model_id,
            returned_count=len(results),
            results=results,
        )
