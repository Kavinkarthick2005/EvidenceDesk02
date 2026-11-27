"""Provider-neutral cross-encoder chunk reranker interface for EvidenceDesk."""

from collections.abc import Sequence
import math
from typing import Protocol, Self, runtime_checkable
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.retrieval import RerankedRetrievedChunk, RetrievedChunk


class RerankerConfig(BaseModel):
    """Configuration for cross-encoder reranking.

    Attributes:
        model_name: Canonical model identifier or HuggingFace repo ID.
        top_n: Maximum number of reranked candidates to return.
        max_candidates: Upper bound on candidate pool passed to reranker.
        batch_size: Inference batch size for cross-encoder pairs.
    """

    model_config = ConfigDict(frozen=True)

    model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model identifier or path.",
    )
    top_n: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Default number of top reranked chunks to return.",
    )
    max_candidates: int = Field(
        default=50,
        ge=1,
        le=100,
        description="Maximum permissible candidate pool size for reranking.",
    )
    batch_size: int = Field(
        default=16,
        ge=1,
        le=64,
        description="Inference batch size.",
    )
    fusion_alpha: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional alpha parameter in [0.0, 1.0] for linear score fusion combining normalized initial retrieval score with sigmoid cross-encoder score. If None, pure cross-encoder ranking is applied.",
    )
    abstention_threshold: float | None = Field(
        default=None,
        description="Optional raw cross-encoder logit threshold for coarse retrieval rejection. When set, candidates are rejected if max raw cross-encoder score < threshold. Kept disabled (None) by default.",
    )

    @field_validator("abstention_threshold")
    @classmethod
    def validate_abstention_threshold(cls, v: float | None) -> float | None:
        """Validate that abstention_threshold is a finite float if configured."""
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"abstention_threshold must be a float or int, got {type(v).__name__}.")
            if not math.isfinite(v):
                raise ValueError("abstention_threshold must be a finite float.")
            return float(v)
        return v

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        """Ensure top_n does not exceed max_candidates."""
        if self.top_n > self.max_candidates:
            raise ValueError(
                f"top_n ({self.top_n}) cannot exceed max_candidates ({self.max_candidates})."
            )
        return self


def compute_sigmoid(logit: float) -> float:
    """Compute numerically stable sigmoid of a real-valued logit into (0.0, 1.0).

    Treats the output strictly as a transformed ranking score, NOT a calibrated probability.
    Handles extreme positive and negative logits safely without floating-point overflow.
    """
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def apply_score_fusion(
    candidates: Sequence[RerankedRetrievedChunk],
    alpha: float,
) -> list[RerankedRetrievedChunk]:
    """Apply min-max RRF and sigmoid cross-encoder score fusion to candidate chunks.

    Formula:
        S_fused = (1 - alpha) * RRF_norm + alpha * sigmoid(cross_encoder_logit)

    Rules:
    - RRF_norm is min-max normalized within each candidate pool.
    - If max RRF equals min RRF (or single candidate), use 1.0 for all candidates.
    - Empty candidate pools return an empty list safely.
    - Sigmoid outputs are treated strictly as transformed ranking scores, NOT calibrated probabilities.
    - Preserves original reranker_score and rrf_score/initial_score for diagnostics.
    """
    if not candidates:
        return []

    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"fusion_alpha must be between 0.0 and 1.0, got {alpha}.")

    raw_rrf_scores = [
        c.rrf_score if c.rrf_score is not None else c.initial_score
        for c in candidates
    ]
    min_rrf = min(raw_rrf_scores)
    max_rrf = max(raw_rrf_scores)

    if math.isclose(max_rrf, min_rrf, abs_tol=1e-12):
        norm_rrf = [1.0] * len(candidates)
    else:
        norm_rrf = [(s - min_rrf) / (max_rrf - min_rrf) for s in raw_rrf_scores]

    fused_candidates: list[RerankedRetrievedChunk] = []
    for c, rrf_n in zip(candidates, norm_rrf, strict=True):
        ce_score = compute_sigmoid(c.reranker_score)
        fused_val = (1.0 - alpha) * rrf_n + alpha * ce_score
        updated = c.model_copy(
            update={
                "fused_score": fused_val,
                "fusion_alpha": alpha,
                "score": fused_val,
            }
        )
        fused_candidates.append(updated)

    return fused_candidates


def sort_reranked_candidates(
    candidates: Sequence[RerankedRetrievedChunk],
    fusion_alpha: float | None = None,
) -> list[RerankedRetrievedChunk]:
    """Deterministically sort reranked candidates.

    If fusion_alpha is configured:
    Applies score fusion and sorts using the 4-tier tie-breaking hierarchy:
    1. Primary: fused_score DESC (higher fused score first)
    2. Secondary: initial_rank ASC (prior retrieval position)
    3. Tertiary: document_id ASC (deterministic UUID string comparison)
    4. Quaternary: chunk_index ASC (original passage sequence)

    If fusion_alpha is None:
    Maintains backwards-compatible sorting:
    1. Primary: reranker_score DESC (higher relevance first)
    2. Secondary: initial_rank ASC
    3. Tertiary: document_id ASC
    4. Quaternary: chunk_index ASC
    """
    if not candidates:
        return []

    if fusion_alpha is not None:
        fused_items = apply_score_fusion(candidates, fusion_alpha)
        return sorted(
            fused_items,
            key=lambda c: (
                -(c.fused_score if c.fused_score is not None else float("-inf")),
                c.initial_rank,
                str(c.document_id),
                c.chunk_index,
            ),
        )

    return sorted(
        candidates,
        key=lambda c: (-c.reranker_score, c.initial_rank, str(c.document_id), c.chunk_index),
    )


def evaluate_coarse_abstention_gate(
    candidates: Sequence[RetrievedChunk],
    threshold: float | None,
) -> tuple[bool, float | None]:
    """Evaluate Tier 1 retrieval coarse abstention gate over candidate chunks.

    Separation of concerns:
    - Purely evaluates raw cross-encoder logits (reranker_score) across candidates.
    - NEVER uses fused_score, rrf_score, or cosine similarity for answerability decisions.
    - Uses a consistent >= acceptance convention:
      - ACCEPTED (is_accepted = True) if max_logit >= threshold.
      - REJECTED (is_accepted = False) only if max_logit < threshold.
    - When threshold is None (gate disabled):
      Always returns (True, max_logit) (or (True, None) if empty).
    - Missing reranker scores are handled safely without exception.
    - Empty candidate pools return (False, None) when threshold is set, (True, None) when disabled.
    - Exact boundary behavior: max_logit == threshold results in True (accepted).

    Args:
        candidates: Retrieved candidate chunks to inspect.
        threshold: Optional raw cross-encoder logit threshold. If None, gate is disabled.

    Returns:
        tuple of (is_accepted: bool, max_raw_logit: float | None).
    """
    if threshold is None:
        raw_logits = [
            c.reranker_score
            for c in candidates
            if getattr(c, "reranker_score", None) is not None
            and isinstance(c.reranker_score, (int, float))
            and not isinstance(c.reranker_score, bool)
            and math.isfinite(c.reranker_score)
        ]
        max_logit = max(raw_logits) if raw_logits else None
        return True, max_logit

    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not math.isfinite(threshold):
        raise ValueError(
            f"reranker_abstention_threshold must be a finite float or int, got {threshold} ({type(threshold).__name__})."
        )

    thresh_val = float(threshold)

    if not candidates:
        return False, None

    raw_logits = [
        c.reranker_score
        for c in candidates
        if getattr(c, "reranker_score", None) is not None
        and isinstance(c.reranker_score, (int, float))
        and not isinstance(c.reranker_score, bool)
        and math.isfinite(c.reranker_score)
    ]

    if not raw_logits:
        # Candidates present, but none have valid raw reranker scores (missing reranker scores)
        return False, None

    max_logit = max(raw_logits)
    is_accepted = max_logit >= thresh_val
    return is_accepted, max_logit


@runtime_checkable
class RerankerProvider(Protocol):
    """Abstract interface defining cross-encoder candidate reranking capabilities."""

    @property
    def model_id(self) -> str:
        """Canonical identifier of the active cross-encoder model."""
        ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_n: int | None = None,
        fusion_alpha: float | None = None,
    ) -> list[RerankedRetrievedChunk]:
        """Rerank a sequence of candidate chunks against a query.

        Args:
            query: Natural language query string.
            candidates: Sequence of retrieved candidate chunks (dense, lexical, or hybrid).
            top_n: Optional maximum number of reranked candidates to return.
            fusion_alpha: Optional score fusion alpha parameter override.

        Returns:
            List of RerankedRetrievedChunk instances ordered by reranker_score or fused_score DESC
            with deterministic tie-breaking.

        Raises:
            RerankerCandidateLimitError: If len(candidates) exceeds maximum candidate limit.
            RerankerInferenceError: If cross-encoder inference fails.
        """
        ...
