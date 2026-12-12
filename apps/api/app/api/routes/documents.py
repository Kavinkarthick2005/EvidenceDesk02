"""Document API route handlers integrated with the PostgreSQL durable ingestion queue."""

import errno
import logging
import uuid

from fastapi import APIRouter, Depends, File, Path, Query, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_document_service, require_scope
from app.auth.permissions import Scope
from app.auth.schemas import SecurityContext
from app.core.config import Settings, get_settings
from app.core.resource_protection import DiskReservationManager, InsufficientDiskHeadroomError
from app.models.document import DocumentStatus
from app.models.ingestion_job import IngestionJobStatus
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentIngestionStatusResponse,
    DocumentListResponse,
    DocumentResponse,
    IngestionJobPublicStatus,
)
from app.services.document import DocumentService
from app.services.exceptions import DocumentBusyError, DocumentSizeLimitError, DocumentStorageError
from app.services.ingestion_queue import IngestionJobQueueService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


def _notify_ingestion_worker(request: Request) -> None:
    """Wake the lifespan-managed worker supervisor strictly after a DB transaction has committed."""
    worker = getattr(request.app.state, "ingestion_worker", None)
    if worker is not None:
        worker.notify()


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and register a document",
    description=(
        "Accepts a multipart file upload, validates format and upload-size limits, "
        "persists the raw file in storage, and atomically records document metadata and "
        "(when auto_ingest=true) an ingestion job in PostgreSQL bound to the authenticated workspace."
    ),
)
async def upload_document(
    request: Request,
    file: UploadFile = File(
        ...,
        description="Document file to upload (PDF, Markdown, or plain text)",
    ),
    auto_ingest: bool = Query(
        default=True,
        description="Whether to atomically enqueue durable extraction, chunking, and embedding.",
    ),
    ctx: SecurityContext = Depends(require_scope(Scope.DOCUMENTS_WRITE)),
    service: DocumentService = Depends(get_document_service),
    settings: Settings = Depends(get_settings),
) -> DocumentResponse:
    """Handle multipart document upload with size limit enforcement and atomic job enqueue."""
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    content = bytearray()
    try:
        while chunk := await file.read(64 * 1024):
            content.extend(chunk)
            if len(content) > max_bytes:
                raise DocumentSizeLimitError(
                    f"Document size exceeds configured maximum of {max_bytes} bytes "
                    f"({settings.MAX_UPLOAD_SIZE_MB} MB)."
                )
    finally:
        await file.close()

    filename = file.filename or ""
    content_type = file.content_type or ""

    disk_mgr = getattr(request.app.state, "disk_reservations", None)
    if disk_mgr is None:
        disk_mgr = DiskReservationManager()
        request.app.state.disk_reservations = disk_mgr

    reserved = disk_mgr.reserve(
        len(content),
        storage_root=settings.resolved_document_storage_path,
        min_free_mb=settings.MIN_FREE_DISK_MB,
    )
    try:
        document = await run_in_threadpool(
            service.create_document,
            content=bytes(content),
            original_filename=filename,
            content_type=content_type,
            workspace_id=ctx.workspace_id,
            created_by_user_id=ctx.user_id,
            enqueue_job=auto_ingest,
            max_attempts=settings.INGESTION_MAX_ATTEMPTS,
            max_pending_per_workspace=settings.INGESTION_MAX_PENDING_JOBS_PER_WORKSPACE,
            max_pending_global=settings.INGESTION_MAX_PENDING_JOBS_GLOBAL,
        )
    except DocumentStorageError as err:
        cause = getattr(err, "__cause__", None)
        if getattr(cause, "errno", None) == errno.ENOSPC or "No space left" in str(err):
            raise InsufficientDiskHeadroomError("Insufficient storage capacity available to persist upload.") from err
        raise
    finally:
        disk_mgr.release(reserved)

    # Notify worker ONLY after Document + IngestionJob committed cleanly
    if auto_ingest:
        _notify_ingestion_worker(request)

    return DocumentResponse.model_validate(document)


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List documents for current workspace",
    description="Retrieves paginated documents belonging strictly to the caller's active workspace.",
)
async def list_documents(
    skip: int = Query(default=0, ge=0, description="Offset pagination index."),
    limit: int = Query(default=50, ge=1, le=100, description="Maximum documents to return."),
    status_filter: DocumentStatus | None = Query(default=None, alias="status", description="Filter by document status."),
    ctx: SecurityContext = Depends(require_scope(Scope.DOCUMENTS_READ)),
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """List documents isolated to caller workspace."""
    items, total = await run_in_threadpool(
        service.list_documents,
        workspace_id=ctx.workspace_id,
        status=status_filter,
        skip=skip,
        limit=limit,
    )
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(item) for item in items],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.post(
    "/{document_id}/ingest",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger or retry durable document ingestion",
    description="Enqueues or returns an idempotent pending durable ingestion job unless the document is actively running.",
)
async def trigger_document_ingestion(
    request: Request,
    document_id: uuid.UUID = Path(
        ...,
        description="Unique UUID identifier of the document to ingest",
    ),
    ctx: SecurityContext = Depends(require_scope(Scope.DOCUMENTS_WRITE)),
    service: DocumentService = Depends(get_document_service),
    settings: Settings = Depends(get_settings),
) -> DocumentResponse:
    """Trigger or idempotently inspect durable document ingestion."""

    def _enqueue_or_check():
        doc = service.get_document(document_id, workspace_id=ctx.workspace_id)
        queue_svc = IngestionJobQueueService(service.db)
        active_job = queue_svc.get_active_job_for_document(doc.id, workspace_id=ctx.workspace_id)

        if active_job is not None:
            if active_job.status == IngestionJobStatus.RUNNING:
                raise DocumentBusyError(f"Document '{document_id}' is currently being processed.")
            # Already QUEUED or RETRY_WAIT: idempotent return
            return doc, (active_job.status == IngestionJobStatus.QUEUED)

        if doc.status == DocumentStatus.PROCESSING:
            raise DocumentBusyError(f"Document '{document_id}' is currently being processed.")

        job, _ = queue_svc.enqueue_job(
            workspace_id=ctx.workspace_id,
            document_id=doc.id,
            max_attempts=settings.INGESTION_MAX_ATTEMPTS,
            max_pending_per_workspace=settings.INGESTION_MAX_PENDING_JOBS_PER_WORKSPACE,
            max_pending_global=settings.INGESTION_MAX_PENDING_JOBS_GLOBAL,
            commit=True,
        )
        return doc, (job.status == IngestionJobStatus.QUEUED)

    doc, should_notify = await run_in_threadpool(_enqueue_or_check)
    if should_notify:
        _notify_ingestion_worker(request)

    return DocumentResponse.model_validate(doc)


@router.get(
    "/{document_id}/ingestion",
    response_model=DocumentIngestionStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve durable ingestion job status",
    description="Returns sanitized ingestion job lifecycle metadata scoped strictly to the caller's workspace.",
)
def get_document_ingestion_status(
    document_id: uuid.UUID = Path(
        ...,
        description="Unique UUID identifier of the document",
    ),
    ctx: SecurityContext = Depends(require_scope(Scope.DOCUMENTS_READ)),
    service: DocumentService = Depends(get_document_service),
) -> DocumentIngestionStatusResponse:
    """Retrieve document ingestion status without exposing attempt tokens, worker IDs, or traces."""
    doc = service.get_document(document_id, workspace_id=ctx.workspace_id)
    job = IngestionJobQueueService(service.db).get_latest_job_for_document(
        doc.id,
        workspace_id=ctx.workspace_id,
    )
    return DocumentIngestionStatusResponse(
        document_id=doc.id,
        document_status=doc.status,
        job=IngestionJobPublicStatus.model_validate(job) if job is not None else None,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve document metadata",
    description="Retrieves persisted metadata for a document by its UUID, scoped to current workspace.",
)
def get_document(
    document_id: uuid.UUID = Path(
        ...,
        description="Unique UUID identifier of the document",
    ),
    ctx: SecurityContext = Depends(require_scope(Scope.DOCUMENTS_READ)),
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Retrieve document metadata without exposing internal filesystem paths."""
    document = service.get_document(document_id, workspace_id=ctx.workspace_id)
    return DocumentResponse.model_validate(document)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete a document",
    description=(
        "Fences any active ingestion job, removes the document database record "
        "(cascading jobs/chunks/embeddings), and unlinks its underlying storage file."
    ),
)
def delete_document(
    document_id: uuid.UUID = Path(
        ...,
        description="Unique UUID identifier of the document to delete",
    ),
    ctx: SecurityContext = Depends(require_scope(Scope.DOCUMENTS_DELETE)),
    service: DocumentService = Depends(get_document_service),
) -> DocumentDeleteResponse:
    """Delete document record and associated file storage."""
    service.delete_document(document_id, ctx=ctx)
    return DocumentDeleteResponse(
        id=document_id,
        status="deleted",
        message="Document deleted successfully",
    )
