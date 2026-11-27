"""EvidenceDesk cross-encoder chunk reranking package."""

import logging

from app.core.config import Settings, get_settings
from app.reranking.exceptions import (
    RerankerCandidateLimitError,
    RerankerConfigurationError,
    RerankerDisabledError,
    RerankerError,
    RerankerInferenceError,
)
from app.reranking.interface import (
    RerankerConfig,
    RerankerProvider,
    apply_score_fusion,
    compute_sigmoid,
    evaluate_coarse_abstention_gate,
    sort_reranked_candidates,
)
from app.reranking.cross_encoder import SentenceTransformersCrossEncoderProvider
from app.reranking.mock import DeterministicMockReranker

logger = logging.getLogger(__name__)

_reranker_provider_instance: RerankerProvider | None = None


def get_reranker_provider(settings: Settings | None = None) -> RerankerProvider | None:
    """Return a configured RerankerProvider instance or None if reranking is disabled.

    Inspects settings.RERANKER_PROVIDER:
    - 'none' (default): Returns None; reranking is disabled and never silently falls back to a mock.
    - 'mock': Returns DeterministicMockReranker for test suites.
    - 'sentence_transformers': Returns SentenceTransformersCrossEncoderProvider.

    Args:
        settings: Optional Settings instance. Defaults to get_settings().

    Returns:
        Configured RerankerProvider or None.

    Raises:
        RerankerConfigurationError: If configured provider is unknown.
    """
    global _reranker_provider_instance
    app_settings = settings or get_settings()

    if settings is not None or _reranker_provider_instance is None:
        provider_name = getattr(app_settings, "RERANKER_PROVIDER", "none").lower().strip()

        if provider_name == "none":
            return None

        if provider_name == "mock":
            config = RerankerConfig(
                model_name=getattr(app_settings, "RERANKER_MODEL", "mock-reranker-v1"),
                top_n=getattr(app_settings, "RERANKER_TOP_N", 5),
                max_candidates=getattr(app_settings, "RERANKER_MAX_CANDIDATES", 50),
                batch_size=getattr(app_settings, "RERANKER_BATCH_SIZE", 16),
                fusion_alpha=getattr(app_settings, "RERANKER_FUSION_ALPHA", None),
                abstention_threshold=getattr(app_settings, "RERANKER_ABSTENTION_THRESHOLD", None),
            )
            provider = DeterministicMockReranker(config=config)
        elif provider_name == "sentence_transformers":
            config = RerankerConfig(
                model_name=getattr(app_settings, "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
                top_n=getattr(app_settings, "RERANKER_TOP_N", 5),
                max_candidates=getattr(app_settings, "RERANKER_MAX_CANDIDATES", 50),
                batch_size=getattr(app_settings, "RERANKER_BATCH_SIZE", 16),
                fusion_alpha=getattr(app_settings, "RERANKER_FUSION_ALPHA", None),
                abstention_threshold=getattr(app_settings, "RERANKER_ABSTENTION_THRESHOLD", None),
            )
            provider = SentenceTransformersCrossEncoderProvider(config=config)
        else:
            raise RerankerConfigurationError(
                f"Unsupported RERANKER_PROVIDER: '{provider_name}'. "
                "Supported values are: 'none', 'mock', 'sentence_transformers'."
            )

        if settings is None:
            _reranker_provider_instance = provider
        return provider

    return _reranker_provider_instance


__all__ = [
    "DeterministicMockReranker",
    "RerankerCandidateLimitError",
    "RerankerConfig",
    "RerankerConfigurationError",
    "RerankerDisabledError",
    "RerankerError",
    "RerankerInferenceError",
    "RerankerProvider",
    "SentenceTransformersCrossEncoderProvider",
    "apply_score_fusion",
    "compute_sigmoid",
    "evaluate_coarse_abstention_gate",
    "get_reranker_provider",
    "sort_reranked_candidates",
]
