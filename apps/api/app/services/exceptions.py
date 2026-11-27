"""Exceptions for EvidenceDesk document application services."""


class DocumentServiceError(Exception):
    """Base exception for all document service errors."""


class DocumentNotFoundError(DocumentServiceError):
    """Raised when a document record or its underlying stored file does not exist."""


class DocumentPermissionDeniedError(DocumentServiceError):
    """Raised when an operation on a document is rejected due to insufficient ownership or role privileges."""


class DocumentValidationError(DocumentServiceError):
    """Raised when document metadata, filename, or payload fails validation."""


class EmptyDocumentError(DocumentValidationError):
    """Raised when document content or required metadata is empty."""


class UnsupportedDocumentTypeError(DocumentValidationError):
    """Raised when the document MIME type or extension is not permitted."""


class DocumentSizeLimitError(DocumentValidationError):
    """Raised when document content exceeds the configured maximum upload limit."""


class DocumentStorageError(DocumentServiceError):
    """Raised when an underlying file storage operation fails."""


class DocumentPersistenceError(DocumentServiceError):
    """Raised when database persistence or transaction commit fails."""


class ChunkServiceError(Exception):
    """Base exception for all chunk service errors."""


class ChunkValidationError(ChunkServiceError):
    """Raised when chunk payload, offsets, ordering, or metadata fails validation."""


class EmptyChunkSetError(ChunkValidationError):
    """Raised when an empty chunk set is provided where chunks are required."""


class ChunkPersistenceError(ChunkServiceError):
    """Raised when chunk persistence, atomic replacement, or transaction commit fails."""


class IngestionError(Exception):
    """Base exception for all ingestion pipeline errors."""


class IngestionExtractionError(IngestionError):
    """Raised when document text or structure extraction fails during ingestion."""


class IngestionChunkingError(IngestionError):
    """Raised when partitioning extracted content into chunks fails during ingestion."""


class IngestionPersistenceError(IngestionError):
    """Raised when persisting or replacing chunks in the database fails during ingestion."""


class DocumentBusyError(IngestionError):
    """Raised when an ingestion claim is rejected because the document is currently being processed by another active worker."""


class StaleJobRecoveryError(IngestionError):
    """Raised when stale job recovery encounters an unexpected error."""


class RetrievalError(Exception):
    """Base exception for all retrieval service errors."""


class InvalidQueryError(RetrievalError):
    """Raised when a query string is empty, whitespace-only, or exceeds character limits."""


class InvalidTopKError(RetrievalError):
    """Raised when top_k parameter is outside the permitted range [1, 50]."""


class InvalidScoreThresholdError(RetrievalError):
    """Raised when score_threshold parameter is outside the valid range [-1.0, 1.0]."""


class RerankerError(RetrievalError):
    """Base exception for all cross-encoder reranking errors."""


class RerankerDisabledError(RerankerError):
    """Raised when reranking is requested but no reranker provider is configured."""


class RerankerConfigurationError(RerankerError):
    """Raised when reranker model, parameters, or candidate bounds are misconfigured."""


class RerankerCandidateLimitError(RerankerError):
    """Raised when candidate count exceeds the maximum allowed reranking capacity."""


class RerankerInferenceError(RerankerError):
    """Raised when cross-encoder inference or candidate scoring fails."""


class EvaluationServiceError(Exception):
    """Base exception for all evaluation service errors."""


class EvaluationRunNotFoundError(EvaluationServiceError):
    """Raised when an evaluation run record does not exist in the database."""


class EvaluationPersistenceError(EvaluationServiceError):
    """Raised when persisting an evaluation run or case results fails."""
