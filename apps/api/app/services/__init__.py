"""Application domain services for EvidenceDesk."""

from app.services.chunk import ChunkPersistenceService
from app.services.document import DocumentService
from app.services.embedding import EmbeddingService
from app.services.exceptions import (
    ChunkPersistenceError,
    ChunkServiceError,
    ChunkValidationError,
    DocumentNotFoundError,
    DocumentPersistenceError,
    DocumentServiceError,
    DocumentSizeLimitError,
    DocumentStorageError,
    DocumentValidationError,
    EmptyChunkSetError,
    EmptyDocumentError,
    IngestionChunkingError,
    IngestionError,
    IngestionExtractionError,
    IngestionPersistenceError,
    InvalidQueryError,
    InvalidScoreThresholdError,
    InvalidTopKError,
    RerankerCandidateLimitError,
    RerankerConfigurationError,
    RerankerDisabledError,
    RerankerError,
    RerankerInferenceError,
    RetrievalError,
    UnsupportedDocumentTypeError,
)
from app.services.fusion import (
    FusedRetrievedChunk,
    RRFConfig,
    RetrievalStrategy,
    reciprocal_rank_fusion,
)
from app.services.ingestion import IngestionResult, IngestionService
from app.services.lexical import LexicalRetrievalService, register_sqlite_fulltext_functions
from app.services.qa import QuestionAnsweringService
from app.services.retrieval import RetrievalService
from app.schemas.retrieval import RerankedRetrievedChunk

__all__ = [
    "ChunkPersistenceError",
    "ChunkPersistenceService",
    "ChunkServiceError",
    "ChunkValidationError",
    "DocumentNotFoundError",
    "DocumentPersistenceError",
    "DocumentService",
    "DocumentServiceError",
    "DocumentSizeLimitError",
    "DocumentStorageError",
    "DocumentValidationError",
    "EmbeddingService",
    "EmptyChunkSetError",
    "EmptyDocumentError",
    "FusedRetrievedChunk",
    "IngestionChunkingError",
    "IngestionError",
    "IngestionExtractionError",
    "IngestionPersistenceError",
    "IngestionResult",
    "IngestionService",
    "InvalidQueryError",
    "InvalidScoreThresholdError",
    "InvalidTopKError",
    "LexicalRetrievalService",
    "QuestionAnsweringService",
    "RRFConfig",
    "RerankedRetrievedChunk",
    "RerankerCandidateLimitError",
    "RerankerConfigurationError",
    "RerankerDisabledError",
    "RerankerError",
    "RerankerInferenceError",
    "RetrievalError",
    "RetrievalService",
    "RetrievalStrategy",
    "UnsupportedDocumentTypeError",
    "reciprocal_rank_fusion",
    "register_sqlite_fulltext_functions",
]
