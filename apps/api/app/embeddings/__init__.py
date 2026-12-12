"""EvidenceDesk embedding package providing interfaces, implementations, and factory."""

import logging
import threading
from typing import Any

from app.core.config import Settings, get_settings
from app.embeddings.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingDimensionMismatchError,
    EmbeddingError,
    EmbeddingInferenceError,
    EmbeddingModelLoadError,
    EmbeddingNonFiniteError,
)
from app.embeddings.interface import EmbeddingProvider
from app.embeddings.mock import DeterministicMockEmbeddingProvider

logger = logging.getLogger(__name__)

_EMBEDDING_CACHE_MAX = 4
_embedding_provider_lock = threading.Lock()
_embedding_provider_cache: dict[tuple[Any, ...], EmbeddingProvider] = {}


def _cache_key(app_settings: Settings) -> tuple[Any, ...]:
    return (
        app_settings.EMBEDDING_PROVIDER.lower().strip(),
        str(app_settings.EMBEDDING_MODEL),
        int(app_settings.EMBEDDING_DIMENSION),
        str(app_settings.EMBEDDING_DEVICE),
        int(app_settings.EMBEDDING_BATCH_SIZE),
        int(app_settings.EMBEDDING_NUM_THREADS) if app_settings.EMBEDDING_NUM_THREADS is not None else None,
    )


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Return a thread-safe, config-keyed EmbeddingProvider instance.

    Caches initialized providers by embedding configuration tuple to avoid
    redundant model weight loading across concurrent retrieval and ingestion
    workers while preventing stale providers when settings change.
    """
    app_settings = settings or get_settings()
    key = _cache_key(app_settings)

    with _embedding_provider_lock:
        cached = _embedding_provider_cache.get(key)
        if cached is not None:
            return cached

        provider_type = key[0]
        if provider_type in ("mock", "deterministic_mock"):
            provider: EmbeddingProvider = DeterministicMockEmbeddingProvider(
                model_id=app_settings.EMBEDDING_MODEL,
                dimension=app_settings.EMBEDDING_DIMENSION,
            )
        elif provider_type in ("sentence_transformers", "sentence-transformers"):
            from app.embeddings.sentence_transformers import SentenceTransformersEmbeddingProvider

            provider = SentenceTransformersEmbeddingProvider(
                model_name_or_path=app_settings.EMBEDDING_MODEL,
                expected_dimension=app_settings.EMBEDDING_DIMENSION,
                device=app_settings.EMBEDDING_DEVICE,
                batch_size=app_settings.EMBEDDING_BATCH_SIZE,
                num_threads=app_settings.EMBEDDING_NUM_THREADS,
            )
        else:
            raise EmbeddingConfigurationError(
                f"Unsupported EMBEDDING_PROVIDER '{app_settings.EMBEDDING_PROVIDER}'. "
                f"Supported providers: 'mock', 'sentence_transformers'."
            )

        # Enforce that discovered provider dimension strictly satisfies the schema expectation
        if provider.dimension != app_settings.EMBEDDING_DIMENSION:
            raise EmbeddingDimensionMismatchError(
                f"Configured provider '{provider.model_id}' dimension {provider.dimension} "
                f"does not match required schema dimension {app_settings.EMBEDDING_DIMENSION}."
            )

        if len(_embedding_provider_cache) >= _EMBEDDING_CACHE_MAX:
            oldest_key = next(iter(_embedding_provider_cache))
            _embedding_provider_cache.pop(oldest_key, None)
        _embedding_provider_cache[key] = provider
        return provider


def reset_embedding_state() -> None:
    """Reset cached embedding provider instances (used for test isolation)."""
    with _embedding_provider_lock:
        _embedding_provider_cache.clear()


__all__ = [
    "DeterministicMockEmbeddingProvider",
    "EmbeddingConfigurationError",
    "EmbeddingDimensionMismatchError",
    "EmbeddingError",
    "EmbeddingInferenceError",
    "EmbeddingModelLoadError",
    "EmbeddingNonFiniteError",
    "EmbeddingProvider",
    "get_embedding_provider",
    "reset_embedding_state",
]
