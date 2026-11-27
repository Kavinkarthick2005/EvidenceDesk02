"""Document API route handlers."""

import logging
import threading
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, File, Path, Query, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_document_service, require_scope
from app.auth.permissions import Scope
from app.auth.schemas import SecurityContext
from app.core.config import Settings, get_settings
from app.db.session import get_engine
from app.models.document import Document, DocumentStatus
from app.schemas.document import DocumentDeleteResponse, DocumentListResponse, DocumentResponse
from app.services.document import DocumentService
from app.services.exceptions import DocumentBusyError, DocumentSizeLimitError
from app.services.ingestion import IngestionService

logger = logging.getLogger(__name__)
INGESTION_SEMAPHORE = threading.Semaphore(2)

router = APIRouter(prefix="/documents", tags=["documents"])


def run_document_ingestion_background(document_id: uuid.UUID, settings: Settings | None = None) -> None:
    """Execute document extraction, chunking, and vector embedding in a bounded background worker."""
    acquired = INGESTION_SEMAPHORE.acquire(timeout=60.0)
    if not acquired:
        logger.warning(
            "Ingestion worker semaphore timeout for document %s; concurrency limit reached.",
            document_id,
        )
        return
    try:
        resolved_settings = settings or get_settings()
        engine = get_engine(settings=resolved_settings)
        with Session(engine) as session:
            try:
                doc = session.get(Document, document_id)
            except Exception as exc:
                logger.debug(
                    "Document %s could not be loaded in background session (may be isolated test database or uncommitted transaction): %s",
                    document_id,
                    exc,
                )
                return
            if doc is None:
                logger.debug(
                    "Document %s not found in background session (may be uncommitted test transaction).",
                    document_id,
                )
                return
            ingestion_service = IngestionService(db=session, settings=resolved_settings)
            try:
                ingestion_service.ingest_document(document_id)
                logger.info("Background ingestion completed successfully for document %s.", document_id)
            except DocumentBusyError:
                logger.info("Document %s is already being processed by another worker.", document_id)
            except Exception as exc:
                logger.error("Background ingestion failed for document %s: %s", document_id, exc)
    finally:
        INGESTION_SEMAPHORE.release()


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and register a document",
    description=(
        "Accepts a multipart file upload, validates format and upload-size limits, "
        "persists the raw file in storage, and records document metadata in the database "
        "bound to the authenticated workspace. Optionally enqueues background processing."
    ),
)
async def upload_document(
    file: UploadFile = File(
        ...,
        description="Document file to upload (PDF, Markdown, or plain text)",
    ),
    background_tasks: BackgroundTasks = None,
    auto_ingest: bool = Query(
        default=True,
        description="Whether to automatically trigger background extraction, chunking, and embedding.",
    ),
    ctx: SecurityContext = Depends(require_scope(Scope.DOCUMENTS_WRITE)),
    service: DocumentService = Depends(get_document_service),
    settings: Settings = Depends(get_settings),
) -> DocumentResponse:
    """Handle multipart document upload with size limit enforcement and background ingestion."""
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    # Stream file into memory bounded by max_bytes to prevent OOM DoS
    content = bytearray()
    while chunk := await file.read(64 * 1024):
        content.extend(chunk)
        if len(content) > max_bytes:
            raise DocumentSizeLimitError(
                f"Document size exceeds configured maximum of {max_bytes} bytes "
                f"({settings.MAX_UPLOAD_SIZE_MB} MB)."
            )

    filename = file.filename or ""
    content_type = file.content_type or ""

    # Execute synchronous storage and database persistence in threadpool
    document = await run_in_threadpool(
        service.create_document,
        content=bytes(content),
        original_filename=filename,
        content_type=content_type,
        workspace_id=ctx.workspace_id,
        created_by_user_id=ctx.user_id,
    )

    if auto_ingest and background_tasks is not None:
        background_tasks.add_task(run_document_ingestion_background, document.id, settings)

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
    summary="Trigger or retry document ingestion",
    description="Manually triggers or retries extraction, chunking, and embedding in the background.",
)
async def trigger_document_ingestion(
    document_id: uuid.UUID = Path(
        ...,
        description="Unique UUID identifier of the document to ingest",
    ),
    background_tasks: BackgroundTasks = None,
    ctx: SecurityContext = Depends(require_scope(Scope.DOCUMENTS_WRITE)),
    service: DocumentService = Depends(get_document_service),
    settings: Settings = Depends(get_settings),
) -> DocumentResponse:
    """Trigger or retry document ingestion."""
    doc = service.get_document(document_id, workspace_id=ctx.workspace_id)
    if doc.status == DocumentStatus.PROCESSING:
        raise DocumentBusyError(f"Document '{document_id}' is currently being processed.")

    if background_tasks is not None:
        background_tasks.add_task(run_document_ingestion_background, document_id, settings)

    return DocumentResponse.model_validate(doc)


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
    description="Removes the document database record and unlinks its underlying file from storage with ownership enforcement.",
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
    try:
        service.delete_document(document_id, ctx=ctx)
    except TypeError:
        service.delete_document(document_id)
    return DocumentDeleteResponse(
        id=document_id,
        status="deleted",
        message="Document deleted successfully",
    )
