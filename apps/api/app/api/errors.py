"""Domain exception handlers for FastAPI application with correlation ID propagation."""

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.middleware import get_current_request_id
from app.core.config import get_settings
from app.core.metrics import metrics_registry
from app.core.resource_protection import (
    GenerationExecutionTimeoutError,
    GenerationSaturationError,
    InsufficientDiskHeadroomError,
)
from app.evaluation.runner import (
    DatasetNotFoundError,
    EvaluationRunnerError,
    InvalidEvaluationConfigError,
    LiveModelEvaluationNotPermittedError,
)
from app.generation.exceptions import (
    GenerationConnectionError,
    GenerationError,
    GenerationTimeoutError,
)
from app.services.exceptions import (
    APIKeyConflictError,
    APIKeyNotFoundError,
    DocumentBusyError,
    DocumentNotFoundError,
    DocumentPermissionDeniedError,
    DocumentPersistenceError,
    DocumentServiceError,
    DocumentSizeLimitError,
    DocumentStorageError,
    DocumentValidationError,
    EmptyDocumentError,
    EvaluationPersistenceError,
    EvaluationRunNotFoundError,
    EvaluationServiceError,
    IngestionJobConflictError,
    IngestionJobLeaseError,
    IngestionJobNotFoundError,
    IngestionJobValidationError,
    InvalidQueryError,
    InvalidScoreThresholdError,
    InvalidTopKError,
    MemberConflictError,
    MemberNotFoundError,
    QueueCapacityExceededError,
    RerankerCandidateLimitError,
    RerankerConfigurationError,
    RerankerDisabledError,
    RetrievalError,
    TenantPermissionDeniedError,
    TenantServiceError,
    TenantValidationError,
    UnsupportedDocumentTypeError,
    UserConflictError,
    UserNotFoundError,
    WorkspaceConflictError,
    WorkspaceNotFoundError,
)

logger = logging.getLogger(__name__)


def _error_response(
    request: Request,
    status_code: int,
    detail: Any,
    headers: dict[str, str] | None = None,
    error_code: str | None = None,
) -> JSONResponse:
    """Construct a sanitized JSON error response enriched with correlation ID."""
    req_id = getattr(request.state, "request_id", None) or get_current_request_id()
    resp_headers = dict(headers or {})
    if req_id and req_id != "-":
        resp_headers["X-Request-ID"] = req_id

    settings_provider = request.app.dependency_overrides.get(get_settings, get_settings)
    if getattr(settings_provider(), "METRICS_ENABLED", True):
        s_class = f"{status_code // 100}xx" if 200 <= status_code < 600 else "other"
        code_label = error_code or f"http_{status_code}"
        metrics_registry.http_errors_total.inc(error_code=code_label, status_class=s_class)

    content: dict[str, Any] = {"detail": detail}
    if req_id and req_id != "-":
        content["request_id"] = req_id

    return JSONResponse(status_code=status_code, content=content, headers=resp_headers)


def register_exception_handlers(app: FastAPI) -> None:
    """Register application domain and observability exception handlers with the FastAPI application.

    Translates domain service exceptions into predictable, standard HTTP responses
    without leaking internal database details, SQL queries, filesystem paths, or credentials.
    Enriches all error responses with the active request correlation ID.
    """

    @app.exception_handler(DocumentNotFoundError)
    async def document_not_found_handler(
        request: Request,
        exc: DocumentNotFoundError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_404_NOT_FOUND, str(exc))

    @app.exception_handler(DocumentPermissionDeniedError)
    async def document_permission_denied_handler(
        request: Request,
        exc: DocumentPermissionDeniedError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_403_FORBIDDEN, str(exc))

    @app.exception_handler(DocumentBusyError)
    async def document_busy_handler(
        request: Request,
        exc: DocumentBusyError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_409_CONFLICT, str(exc))

    @app.exception_handler(DocumentSizeLimitError)
    async def document_size_limit_handler(
        request: Request,
        exc: DocumentSizeLimitError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_413_CONTENT_TOO_LARGE, str(exc))

    @app.exception_handler(UnsupportedDocumentTypeError)
    async def unsupported_document_type_handler(
        request: Request,
        exc: UnsupportedDocumentTypeError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc))

    @app.exception_handler(EmptyDocumentError)
    async def empty_document_handler(
        request: Request,
        exc: EmptyDocumentError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(DocumentValidationError)
    async def document_validation_handler(
        request: Request,
        exc: DocumentValidationError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(DocumentPersistenceError)
    async def document_persistence_handler(
        request: Request,
        exc: DocumentPersistenceError,
    ) -> JSONResponse:
        logger.error("Database persistence failure: %s", exc, exc_info=True)
        return _error_response(request, status.HTTP_500_INTERNAL_SERVER_ERROR, "Database persistence failure.")

    @app.exception_handler(DocumentStorageError)
    async def document_storage_handler(
        request: Request,
        exc: DocumentStorageError,
    ) -> JSONResponse:
        logger.error("Document storage failure: %s", exc, exc_info=True)
        return _error_response(request, status.HTTP_500_INTERNAL_SERVER_ERROR, "Document storage operation failed.")

    @app.exception_handler(DocumentServiceError)
    async def document_service_handler(
        request: Request,
        exc: DocumentServiceError,
    ) -> JSONResponse:
        logger.error("Document service general error: %s", exc, exc_info=True)
        return _error_response(request, status.HTTP_500_INTERNAL_SERVER_ERROR, "An internal service error occurred.")

    @app.exception_handler(InvalidQueryError)
    async def invalid_query_handler(
        request: Request,
        exc: InvalidQueryError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(InvalidTopKError)
    async def invalid_top_k_handler(
        request: Request,
        exc: InvalidTopKError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(InvalidScoreThresholdError)
    async def invalid_score_threshold_handler(
        request: Request,
        exc: InvalidScoreThresholdError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(RerankerDisabledError)
    async def reranker_disabled_handler(
        request: Request,
        exc: RerankerDisabledError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(RerankerCandidateLimitError)
    async def reranker_candidate_limit_handler(
        request: Request,
        exc: RerankerCandidateLimitError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(RerankerConfigurationError)
    async def reranker_config_handler(
        request: Request,
        exc: RerankerConfigurationError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(RetrievalError)
    async def retrieval_error_handler(
        request: Request,
        exc: RetrievalError,
    ) -> JSONResponse:
        logger.error("Retrieval operation failure: %s", exc, exc_info=True)
        return _error_response(request, status.HTTP_500_INTERNAL_SERVER_ERROR, "Retrieval operation failed.")

    @app.exception_handler(GenerationTimeoutError)
    async def generation_timeout_handler(
        request: Request,
        exc: GenerationTimeoutError,
    ) -> JSONResponse:
        logger.error("Generation request timed out: %s", exc, exc_info=True)
        return _error_response(request, status.HTTP_504_GATEWAY_TIMEOUT, "Answer generation timed out.")

    @app.exception_handler(GenerationConnectionError)
    async def generation_connection_handler(
        request: Request,
        exc: GenerationConnectionError,
    ) -> JSONResponse:
        logger.error("Generation connection failure: %s", exc, exc_info=True)
        return _error_response(
            request, status.HTTP_503_SERVICE_UNAVAILABLE, "Generation service is currently unavailable."
        )

    @app.exception_handler(GenerationError)
    async def generation_error_handler(
        request: Request,
        exc: GenerationError,
    ) -> JSONResponse:
        logger.error("Generation operation failure: %s", exc, exc_info=True)
        return _error_response(request, status.HTTP_500_INTERNAL_SERVER_ERROR, "Answer generation failed.")

    @app.exception_handler(EvaluationRunNotFoundError)
    async def evaluation_run_not_found_handler(
        request: Request,
        exc: EvaluationRunNotFoundError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_404_NOT_FOUND, str(exc))

    @app.exception_handler(DatasetNotFoundError)
    async def dataset_not_found_handler(
        request: Request,
        exc: DatasetNotFoundError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_404_NOT_FOUND, str(exc))

    @app.exception_handler(LiveModelEvaluationNotPermittedError)
    async def live_model_not_permitted_handler(
        request: Request,
        exc: LiveModelEvaluationNotPermittedError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(InvalidEvaluationConfigError)
    async def invalid_evaluation_config_handler(
        request: Request,
        exc: InvalidEvaluationConfigError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(EvaluationRunnerError)
    async def evaluation_runner_error_handler(
        request: Request,
        exc: EvaluationRunnerError,
    ) -> JSONResponse:
        logger.error("Evaluation runner operational failure: %s", exc, exc_info=True)
        return _error_response(
            request, status.HTTP_500_INTERNAL_SERVER_ERROR, "An internal error occurred during evaluation execution."
        )

    @app.exception_handler(EvaluationPersistenceError)
    async def evaluation_persistence_handler(
        request: Request,
        exc: EvaluationPersistenceError,
    ) -> JSONResponse:
        logger.error("Evaluation persistence failure: %s", exc, exc_info=True)
        return _error_response(
            request, status.HTTP_500_INTERNAL_SERVER_ERROR, "Database persistence failure for evaluation run."
        )

    @app.exception_handler(EvaluationServiceError)
    async def evaluation_service_handler(
        request: Request,
        exc: EvaluationServiceError,
    ) -> JSONResponse:
        logger.error("Evaluation service failure: %s", exc, exc_info=True)
        return _error_response(
            request, status.HTTP_500_INTERNAL_SERVER_ERROR, "An internal error occurred during evaluation."
        )

    @app.exception_handler(WorkspaceNotFoundError)
    @app.exception_handler(MemberNotFoundError)
    @app.exception_handler(APIKeyNotFoundError)
    @app.exception_handler(UserNotFoundError)
    async def tenant_not_found_handler(
        request: Request,
        exc: TenantServiceError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_404_NOT_FOUND, str(exc))

    @app.exception_handler(TenantPermissionDeniedError)
    async def tenant_permission_denied_handler(
        request: Request,
        exc: TenantPermissionDeniedError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_403_FORBIDDEN, str(exc))

    @app.exception_handler(WorkspaceConflictError)
    @app.exception_handler(MemberConflictError)
    @app.exception_handler(APIKeyConflictError)
    @app.exception_handler(UserConflictError)
    async def tenant_conflict_handler(
        request: Request,
        exc: TenantServiceError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_409_CONFLICT, str(exc))

    @app.exception_handler(TenantValidationError)
    async def tenant_validation_handler(
        request: Request,
        exc: TenantValidationError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(QueueCapacityExceededError)
    async def queue_capacity_handler(
        request: Request,
        exc: QueueCapacityExceededError,
    ) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_429_TOO_MANY_REQUESTS,
            str(exc),
            headers={"Retry-After": "5"},
        )

    @app.exception_handler(IngestionJobNotFoundError)
    async def ingestion_job_not_found_handler(
        request: Request,
        exc: IngestionJobNotFoundError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_404_NOT_FOUND, str(exc))

    @app.exception_handler(IngestionJobConflictError)
    @app.exception_handler(IngestionJobLeaseError)
    async def ingestion_job_conflict_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_409_CONFLICT, str(exc))

    @app.exception_handler(IngestionJobValidationError)
    async def ingestion_job_validation_handler(
        request: Request,
        exc: IngestionJobValidationError,
    ) -> JSONResponse:
        return _error_response(request, status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(GenerationSaturationError)
    async def generation_saturation_handler(
        request: Request,
        exc: GenerationSaturationError,
    ) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            str(exc),
            headers={"Retry-After": "5"},
            error_code="generation_saturated",
        )

    @app.exception_handler(GenerationExecutionTimeoutError)
    async def generation_execution_timeout_handler(
        request: Request,
        exc: GenerationExecutionTimeoutError,
    ) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_504_GATEWAY_TIMEOUT,
            str(exc),
            error_code="generation_timeout",
        )

    @app.exception_handler(InsufficientDiskHeadroomError)
    async def insufficient_storage_handler(
        request: Request,
        exc: InsufficientDiskHeadroomError,
    ) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_507_INSUFFICIENT_STORAGE,
            str(exc),
            error_code="insufficient_storage",
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        """Handle standard HTTPExceptions while ensuring correlation ID header is preserved."""
        return _error_response(
            request=request,
            status_code=exc.status_code,
            detail=exc.detail,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        """Sanitize request validation errors without echoing raw credentials or payloads."""
        raw_errors = jsonable_encoder(exc.errors())
        sanitized_errors = []
        for err in raw_errors:
            clean_err = {k: v for k, v in err.items() if k != "input"}
            sanitized_errors.append(clean_err)
        return _error_response(
            request=request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=sanitized_errors,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        """Catch-all top-level exception handler preventing internal stack or SQL leakage."""
        req_id = getattr(request.state, "request_id", None) or get_current_request_id()
        logger.error(
            "Unhandled server exception on %s %s [req_id=%s]: %s",
            request.method,
            request.url.path,
            req_id,
            exc,
            exc_info=True,
        )
        return _error_response(
            request=request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal server error occurred.",
        )
