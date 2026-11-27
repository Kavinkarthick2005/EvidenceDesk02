"""Reciprocal Rank Fusion (RRF) for hybrid retrieval in EvidenceDesk.

Combines ranked candidate lists from dense semantic search and lexical full-text search
using ordinal rank positions rather than comparing uncalibrated raw scores.
"""

from collections.abc import Sequence
import logging
from typing import Any
import uuid

from app.schemas.retrieval import (
    FusedRetrievedChunk,
    RRFConfig,
    RetrievalStrategy,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

__all__ = [
    "FusedRetrievedChunk",
    "RRFConfig",
    "RetrievalStrategy",
    "reciprocal_rank_fusion",
]


# ==============================================================================
# Fusion Algorithm
# ==============================================================================


def reciprocal_rank_fusion(
    dense_candidates: Sequence[RetrievedChunk],
    lexical_candidates: Sequence[RetrievedChunk],
    config: RRFConfig | None = None,
    top_k: int | None = None,
) -> list[FusedRetrievedChunk]:
    """Merge dense and lexical ranked candidates using Reciprocal Rank Fusion (RRF).

    Args:
        dense_candidates: Ordered sequence of candidates from dense vector search (rank 1 first).
        lexical_candidates: Ordered sequence of candidates from lexical search (rank 1 first).
        config: Optional RRFConfig specifying k and branch weights (defaults to k=60, w=1.0).
        top_k: Optional maximum number of fused candidates to return.

    Returns:
        List of FusedRetrievedChunk instances ordered by:
        1. Fused RRF score DESC (primary).
        2. Document UUID ASC (deterministic document tie-break).
        3. Chunk index ASC (deterministic chunk sequence tie-break).
    """
    cfg = config or RRFConfig()

    # Track distinct chunks by UUID
    chunk_map: dict[uuid.UUID, dict[str, Any]] = {}

    # 1. Process dense rankings (1-based index)
    seen_dense: set[uuid.UUID] = set()
    for idx, chunk in enumerate(dense_candidates, start=1):
        cid = chunk.chunk_id
        if cid in seen_dense:
            continue
        seen_dense.add(cid)

        rrf_contrib = cfg.dense_weight / float(cfg.k + idx)
        chunk_map[cid] = {
            "chunk": chunk,
            "dense_rank": idx,
            "dense_score": chunk.score,
            "cosine_distance": chunk.cosine_distance,
            "lexical_rank": None,
            "lexical_score": None,
            "rrf_score": rrf_contrib,
        }

    # 2. Process lexical rankings (1-based index)
    seen_lexical: set[uuid.UUID] = set()
    for idx, chunk in enumerate(lexical_candidates, start=1):
        cid = chunk.chunk_id
        if cid in seen_lexical:
            continue
        seen_lexical.add(cid)

        rrf_contrib = cfg.lexical_weight / float(cfg.k + idx)
        if cid in chunk_map:
            # Chunk was retrieved by both dense and lexical
            entry = chunk_map[cid]
            entry["rrf_score"] += rrf_contrib
            entry["lexical_rank"] = idx
            entry["lexical_score"] = chunk.score
        else:
            # Chunk was retrieved only by lexical search
            chunk_map[cid] = {
                "chunk": chunk,
                "dense_rank": None,
                "dense_score": None,
                "cosine_distance": None,
                "lexical_rank": idx,
                "lexical_score": chunk.score,
                "rrf_score": rrf_contrib,
            }

    # 3. Construct FusedRetrievedChunk instances
    fused_candidates: list[FusedRetrievedChunk] = []
    for cid, entry in chunk_map.items():
        base_chunk = entry["chunk"]
        fused_score = float(entry["rrf_score"])

        fused_chunk = FusedRetrievedChunk(
            chunk_id=base_chunk.chunk_id,
            document_id=base_chunk.document_id,
            document_filename=base_chunk.document_filename,
            chunk_index=base_chunk.chunk_index,
            text=base_chunk.text,
            score=fused_score,
            rrf_score=fused_score,
            dense_rank=entry["dense_rank"],
            lexical_rank=entry["lexical_rank"],
            dense_score=entry["dense_score"],
            lexical_score=entry["lexical_score"],
            cosine_distance=entry["cosine_distance"],
            page_number=base_chunk.page_number,
            page_numbers=list(base_chunk.page_numbers),
            heading=base_chunk.heading,
            heading_level=base_chunk.heading_level,
            metadata=dict(base_chunk.metadata),
            model_id="hybrid-rrf",
        )
        fused_candidates.append(fused_chunk)

    # 4. Deterministic stable tie-breaking:
    # Primary: rrf_score DESC
    # Secondary: document_id ASC (as string)
    # Tertiary: chunk_index ASC (integer)
    fused_candidates.sort(
        key=lambda c: (-c.rrf_score, str(c.document_id), c.chunk_index),
    )

    if top_k is not None and top_k > 0:
        return fused_candidates[:top_k]

    return fused_candidates
