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


class IngestionJobError(IngestionError):
    """Base exception for PostgreSQL durable ingestion queue operations."""


class IngestionJobNotFoundError(IngestionJobError):
    """Raised when an ingestion job cannot be found inside the target workspace."""


class IngestionJobConflictError(IngestionJobError):
    """Raised when an ingestion job state transition or invariant conflicts."""


class IngestionJobLeaseError(IngestionJobError):
    """Raised when an attempt token or lease is expired, revoked, or superseded."""


class IngestionJobValidationError(IngestionJobError):
    """Raised when queue parameters or sanitized error codes fail validation."""


class QueueCapacityExceededError(IngestionJobError):
    """Raised when workspace or global durable ingestion queue admission limits are reached."""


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


class TenantServiceError(Exception):
    """Base exception for tenant, membership, and API-key management operations."""


class WorkspaceNotFoundError(TenantServiceError):
    """Raised when a workspace does not exist or is inaccessible to the caller."""


class WorkspaceConflictError(TenantServiceError):
    """Raised when workspace creation/update violates uniqueness or state invariants."""


class TenantPermissionDeniedError(TenantServiceError):
    """Raised when caller lacks role hierarchy or scope authority for a tenant operation."""


class TenantValidationError(TenantServiceError):
    """Raised when tenant, membership, or API-key parameters violate validation policy."""


class MemberNotFoundError(TenantServiceError):
    """Raised when a workspace membership or user record does not exist."""


class MemberConflictError(TenantServiceError):
    """Raised when membership mutation conflicts (e.g. duplicate member or last active owner)."""


class APIKeyNotFoundError(TenantServiceError):
    """Raised when an API key does not exist in the workspace."""


class APIKeyConflictError(TenantServiceError):
    """Raised when an API key cannot be rotated or modified in its current state."""


class UserNotFoundError(TenantServiceError):
    """Raised when a user principal does not exist."""


class UserConflictError(TenantServiceError):
    """Raised when creating a user conflicts with an existing unique identifier."""
