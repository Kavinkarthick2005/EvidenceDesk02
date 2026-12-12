"""Document service coordinating local file storage and PostgreSQL persistence.

Architecture Note on Dual-Write Atomicity & Consistency:
The local filesystem and PostgreSQL do not share a single distributed or two-phase
transaction. Therefore:
1. On creation: The file is written to storage first. If the subsequent database
   insert/commit fails, the service immediately rolls back the database transaction
   and attempts to clean up the newly created storage object. If storage cleanup also
   fails, the error is logged and reported without masking the root database error.
2. On deletion: The database record is removed and committed first so the catalog
   never falsely advertises a missing document. Then the storage object is unlinked.
   If storage unlinking fails, a DocumentStorageError is raised and the unlinked file
   remains as an unreferenced orphan. Retries will raise DocumentNotFoundError.
   Missing storage files are handled idempotently.
3. Transaction ownership: The service explicitly manages transaction commits and
   rollbacks on the supplied SQLAlchemy session. Callers must supply a dedicated
   request-scoped session without unrelated uncommitted state.
"""

from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session
import sqlalchemy as sa

from app.auth.schemas import SecurityContext
from app.core.config import Settings, get_settings
from app.models.document import Document, DocumentStatus
from app.models.ingestion_job import IngestionJob
from app.models.workspace import DEFAULT_WORKSPACE_ID
from app.services.exceptions import (
    DocumentNotFoundError,
    DocumentPermissionDeniedError,
    DocumentPersistenceError,
    DocumentSizeLimitError,
    DocumentStorageError,
    DocumentValidationError,
    EmptyDocumentError,
    IngestionJobError,
    UnsupportedDocumentTypeError,
)
from app.services.ingestion_queue import IngestionJobQueueService
from app.storage import get_storage_service
from app.storage.exceptions import (
    StorageError,
    StorageFileNotFoundError,
    StorageSizeLimitError,
    StorageUnsupportedTypeError,
)
from app.storage.interface import StorageService

logger = logging.getLogger(__name__)

_ACTIVE_UPLOAD_LOCK = threading.Lock()
_ACTIVE_UPLOAD_KEYS: set[str] = set()
_UNSET: Any = object()


class DocumentService:
    """Application service managing document ingestion persistence and lifecycle."""

    ALLOWED_MIME_TYPES: dict[str, str] = {
        "application/pdf": ".pdf",
        "text/markdown": ".md",
        "text/plain": ".txt",
        "text/x-markdown": ".md",
    }

    ALLOWED_EXTENSIONS: dict[str, str] = {
        ".pdf": ".pdf",
        ".md": ".md",
        ".markdown": ".md",
        ".txt": ".txt",
    }

    def __init__(
        self,
        db: Session,
        storage: StorageService | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize DocumentService with database session and storage backend.

        Args:
            db: Scoped SQLAlchemy database session.
            storage: Optional StorageService implementation; defaults to configured singleton.
            settings: Optional application Settings instance.
        """
        self.db = db
        self.settings = settings or get_settings()
        self.storage = storage or get_storage_service(self.settings)
        self.max_size_bytes = self.settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    def _validate_and_normalize_format(
        self,
        content_type: str | None,
        filename: str,
    ) -> str:
        """Validate content type and filename against permitted document formats.

        Note on Content Inspection:
            This validation verifies client-provided MIME metadata and filename
            extensions only. It does not inspect the actual byte stream for magic
            numbers, embedded scripts, or valid file structure (which is deferred
            to the document parsing/extraction stage).

        Returns:
            Normalized MIME type string.

        Raises:
            UnsupportedDocumentTypeError: If content type or extension is unsupported.
            DocumentValidationError: If metadata is malformed or exceeds length limits.
        """
        if content_type and len(content_type) > 100:
            raise DocumentValidationError(
                f"Content-type string exceeds maximum length of 100 characters (got {len(content_type)})."
            )

        # 1. Missing or whitespace-only content-type: infer from filename extension
        if not content_type or not content_type.strip():
            ext = Path(filename).suffix.lower()
            if ext in self.ALLOWED_EXTENSIONS:
                for mime, mapped_ext in self.ALLOWED_MIME_TYPES.items():
                    if mapped_ext == ext:
                        return mime
            raise UnsupportedDocumentTypeError(
                f"Missing content type and unsupported or missing file extension '{ext}'. "
                f"Allowed formats: PDF, Markdown, plain text."
            )

        # 2. Provided content-type: normalize parameters and casing
        normalized_mime = content_type.split(";")[0].strip().lower()
        if normalized_mime not in self.ALLOWED_MIME_TYPES:
            raise UnsupportedDocumentTypeError(
                f"Unsupported format: content-type '{content_type}' for filename '{filename}'. "
                f"Allowed formats: PDF, Markdown, plain text."
            )

        # 3. If filename has an extension, verify it is in allowed extensions
        ext = Path(filename).suffix.lower()
        if ext and ext not in self.ALLOWED_EXTENSIONS:
            raise UnsupportedDocumentTypeError(
                f"Unsupported format: file extension '{ext}' for filename '{filename}'. "
                f"Allowed formats: PDF, Markdown, plain text."
            )

        return normalized_mime

    def create_document(
        self,
        content: bytes,
        original_filename: str,
        content_type: str,
        workspace_id: uuid.UUID = DEFAULT_WORKSPACE_ID,
        created_by_user_id: uuid.UUID | None = None,
        *,
        commit: bool = True,
        enqueue_job: bool = False,
        max_attempts: int | None = None,
        max_pending_per_workspace: int | None = None,
        max_pending_global: int | None = None,
    ) -> Document:
        """Validate, store, and record a new document.

        Coordinates local file persistence with database record creation.
        Guarantees that a failed database transaction triggers cleanup of the
        file written to storage for this request.

        Transaction Ownership:
            This method manages the transaction of the provided database session.
            It calls `commit()` on success and `rollback()` on failure. Callers must
            provide a dedicated request-scoped session and must not stage unrelated
            mutations on the session prior to calling this method.

        Args:
            content: Raw document bytes.
            original_filename: Client display filename (max 255 chars).
            content_type: Supplied MIME media type (max 100 chars).

        Returns:
            The persisted Document ORM instance.

        Raises:
            EmptyDocumentError: If content or filename is empty.
            DocumentSizeLimitError: If content exceeds MAX_UPLOAD_SIZE_MB.
            UnsupportedDocumentTypeError: If format is not PDF, Markdown, or plain text.
            DocumentValidationError: If input metadata contains illegal characters or exceeds length limits.
            DocumentPersistenceError: If database commit fails.
            DocumentStorageError: If storage write fails.
        """
        # 1. Validate workspace and filename
        if workspace_id is None:
            raise DocumentValidationError("workspace_id is required to create a document.")
        if not isinstance(workspace_id, uuid.UUID):
            try:
                workspace_id = uuid.UUID(str(workspace_id))
            except (ValueError, TypeError) as err:
                raise DocumentValidationError(f"Invalid workspace_id '{workspace_id}'.") from err

        if not isinstance(original_filename, str) or not original_filename.strip():
            raise EmptyDocumentError("Original filename cannot be empty or whitespace-only.")

        if "\0" in original_filename:
            raise DocumentValidationError("Original filename contains invalid null characters.")

        cleaned_filename = original_filename.strip()
        if len(cleaned_filename) > 255:
            raise DocumentValidationError(
                f"Original filename exceeds maximum length of 255 characters (got {len(cleaned_filename)})."
            )

        # 2. Validate payload bytes
        if not isinstance(content, (bytes, bytearray)):
            raise DocumentValidationError("Document content must be raw bytes.")

        if len(content) == 0:
            raise EmptyDocumentError("Document content cannot be empty (0 bytes).")

        if len(content) > self.max_size_bytes:
            raise DocumentSizeLimitError(
                f"Document size {len(content)} bytes exceeds configured maximum of "
                f"{self.max_size_bytes} bytes ({self.settings.MAX_UPLOAD_SIZE_MB} MB)."
            )

        # 3. Validate format
        normalized_mime = self._validate_and_normalize_format(content_type, cleaned_filename)

        # 4. Calculate hash and byte count from actual bytes
        sha256_hash = hashlib.sha256(content).hexdigest()
        size_bytes = len(content)

        # 5. Store file in storage service
        try:
            storage_key = self.storage.save(
                content,
                content_type=normalized_mime,
                original_filename=cleaned_filename,
            )
        except StorageSizeLimitError as err:
            raise DocumentSizeLimitError(str(err)) from err
        except StorageUnsupportedTypeError as err:
            raise UnsupportedDocumentTypeError(str(err)) from err
        except StorageError as err:
            raise DocumentStorageError(f"Failed to store file content: {err}") from err

        with _ACTIVE_UPLOAD_LOCK:
            _ACTIVE_UPLOAD_KEYS.add(storage_key)

        try:
            return self._create_document_db(
                cleaned_filename=cleaned_filename,
                normalized_mime=normalized_mime,
                size_bytes=size_bytes,
                sha256_hash=sha256_hash,
                storage_key=storage_key,
                workspace_id=workspace_id,
                created_by_user_id=created_by_user_id,
                commit=commit,
                enqueue_job=enqueue_job,
                max_attempts=max_attempts,
                max_pending_per_workspace=max_pending_per_workspace,
                max_pending_global=max_pending_global,
            )
        finally:
            with _ACTIVE_UPLOAD_LOCK:
                _ACTIVE_UPLOAD_KEYS.discard(storage_key)

    def _create_document_db(
        self,
        *,
        cleaned_filename: str,
        normalized_mime: str,
        size_bytes: int,
        sha256_hash: str,
        storage_key: str,
        workspace_id: uuid.UUID,
        created_by_user_id: uuid.UUID | None,
        commit: bool,
        enqueue_job: bool,
        max_attempts: int | None,
        max_pending_per_workspace: int | None,
        max_pending_global: int | None,
    ) -> Document:
        # 6. Create database record
        doc_id = uuid.uuid4()
        document = Document(
            id=doc_id,
            workspace_id=workspace_id,
            created_by_user_id=created_by_user_id,
            original_filename=cleaned_filename,
            content_type=normalized_mime,
            size_bytes=size_bytes,
            sha256=sha256_hash,
            storage_key=storage_key,
            status=DocumentStatus.UPLOADED,
        )

        self.db.add(document)

        # 7. Database persistence with two-phase error distinction
        # Phase A: Flush Document (and optional IngestionJob) inside one transaction.
        # If flush or pre-commit enqueue fails, PostgreSQL has guaranteed aborted/rolled back
        # and storage cleanup is safe.
        try:
            self.db.flush()
            if enqueue_job:
                queue_svc = IngestionJobQueueService(self.db)
                queue_svc.enqueue_job(
                    workspace_id=workspace_id,
                    document_id=document.id,
                    max_attempts=max_attempts or self.settings.INGESTION_MAX_ATTEMPTS,
                    max_pending_per_workspace=max_pending_per_workspace,
                    max_pending_global=max_pending_global,
                    commit=False,
                )
        except IngestionJobError:
            try:
                self.db.rollback()
            except Exception:
                pass
            try:
                self.storage.delete(storage_key)
            except Exception as cleanup_err:
                logger.error(
                    "Storage cleanup failed for key '%s' following pre-commit job enqueue error: %s",
                    storage_key,
                    cleanup_err,
                )
            raise
        except Exception as flush_err:
            try:
                self.db.rollback()
            except Exception:
                pass

            try:
                self.storage.delete(storage_key)
            except Exception as cleanup_err:
                logger.error(
                    "Storage cleanup failed for newly created key '%s' following DB flush failure: %s",
                    storage_key,
                    cleanup_err,
                )
                raise DocumentPersistenceError(
                    f"Database persistence failed during flush: {flush_err}. "
                    f"Additionally, subsequent cleanup of storage file '{storage_key}' failed: {cleanup_err}"
                ) from flush_err

            raise DocumentPersistenceError(
                f"Database persistence failed during flush: {flush_err}"
            ) from flush_err

        if not commit:
            return document

        # Phase B: Issue COMMIT.
        # If commit raises an OperationalError (connection severed, timeout, etc.),
        # the commit outcome is AMBIGUOUS: PostgreSQL may have committed the transaction
        # before the connection dropped. Deleting the storage file in this case risks
        # deleting the file for an active, committed document record.
        # Therefore, we preserve the storage file and fail closed against data loss.
        try:
            self.db.commit()
            self.db.refresh(document)
            return document
        except OperationalError as conn_err:
            try:
                self.db.rollback()
            except Exception:
                pass

            logger.error(
                "Database commit failed with ambiguous operational error for doc '%s', key '%s'. "
                "Preserving storage file to avoid deleting content for a potentially committed row: %s",
                doc_id,
                storage_key,
                conn_err,
            )
            raise DocumentPersistenceError(
                f"Database commit failed with ambiguous connection error: {conn_err}. "
                f"Storage file '{storage_key}' has been preserved to prevent potential data loss."
            ) from conn_err
        except Exception as commit_err:
            try:
                self.db.rollback()
            except Exception:
                pass

            # Non-operational commit failures where connection is intact:
            try:
                self.storage.delete(storage_key)
            except Exception as cleanup_err:
                logger.error(
                    "Storage cleanup failed for newly created key '%s' following DB commit failure: %s",
                    storage_key,
                    cleanup_err,
                )
                raise DocumentPersistenceError(
                    f"Database persistence failed during commit: {commit_err}. "
                    f"Additionally, subsequent cleanup of storage file '{storage_key}' failed: {cleanup_err}"
                ) from commit_err

            raise DocumentPersistenceError(
                f"Database persistence failed during commit: {commit_err}"
            ) from commit_err

    def get_document(
        self,
        document_id: uuid.UUID,
        workspace_id: uuid.UUID | None = DEFAULT_WORKSPACE_ID,
    ) -> Document:
        """Retrieve a document database record by its UUID, strictly scoped to a workspace.

        Args:
            document_id: UUID of the document.
            workspace_id: Owning workspace UUID to strictly scope retrieval.

        Returns:
            The Document ORM instance.

        Raises:
            DocumentValidationError: If workspace_id is missing/None.
            DocumentNotFoundError: If the document record does not exist in the specified scope.
        """
        if workspace_id is None:
            raise DocumentValidationError("workspace_id is required to retrieve a document.")

        if not isinstance(document_id, uuid.UUID):
            try:
                document_id = uuid.UUID(str(document_id))
            except (ValueError, TypeError) as err:
                raise DocumentNotFoundError(f"Invalid document UUID: '{document_id}'") from err

        stmt = sa.select(Document).where(
            Document.id == document_id,
            Document.workspace_id == workspace_id,
        )
        document = self.db.execute(stmt).scalar_one_or_none()

        if document is None:
            raise DocumentNotFoundError(f"Document with ID '{document_id}' not found.")
        return document

    def list_documents(
        self,
        workspace_id: uuid.UUID,
        status: DocumentStatus | None = None,
        skip: int = 0,
        limit: int = 50,
    ) -> tuple[list[Document], int]:
        """List documents scoped strictly to a specific workspace.

        Args:
            workspace_id: UUID of the owning workspace.
            status: Optional lifecycle status filter.
            skip: Offset pagination count.
            limit: Maximum items to return.

        Returns:
            Tuple of (list of Document records, total count).
        """
        if workspace_id is None:
            raise DocumentValidationError("workspace_id is required to list documents.")
        stmt = sa.select(Document).where(Document.workspace_id == workspace_id)
        if status is not None:
            stmt = stmt.where(Document.status == status)

        count_stmt = sa.select(sa.func.count()).select_from(stmt.subquery())
        total = self.db.scalar(count_stmt) or 0

        stmt = stmt.order_by(Document.created_at.desc()).offset(skip).limit(limit)
        items = list(self.db.scalars(stmt).all())
        return items, total

    def read_document_content(
        self,
        document_id: uuid.UUID,
        workspace_id: uuid.UUID | None = DEFAULT_WORKSPACE_ID,
    ) -> bytes:
        """Retrieve the raw stored file bytes for a document by its ID."""
        if workspace_id is None:
            raise DocumentValidationError("workspace_id is required to read document content.")
        document = self.get_document(document_id, workspace_id=workspace_id)

        try:
            return self.storage.read(document.storage_key)
        except StorageFileNotFoundError as err:
            raise DocumentNotFoundError(
                f"Underlying storage file for document '{document_id}' was not found."
            ) from err
        except StorageError as err:
            raise DocumentStorageError(
                f"Failed to read file for document '{document_id}': {err}"
            ) from err

    def delete_document(
        self,
        document_id: uuid.UUID,
        workspace_id: Any = _UNSET,
        ctx: SecurityContext | None = None,
    ) -> None:
        """Delete a document record from the database and unlink its underlying file.

        Consistency Strategy & Orphan-File Risk:
            The database record is deleted and committed first to ensure the catalog
            does not falsely advertise an unavailable file. Missing storage files are
            handled idempotently.

            If file deletion subsequently fails (e.g. disk or permission error), a
            DocumentStorageError is raised. In this scenario, the file remains on
            disk as an unreferenced orphan with an unguessable UUID-based storage key.
            If a caller retries delete_document, it will receive DocumentNotFoundError
            because the database record was already committed as deleted.

        Transaction Ownership:
            This method manages the transaction of the provided database session.
            It calls `commit()` on success and `rollback()` on failure. Callers must
            supply a dedicated request-scoped session.

        Args:
            document_id: UUID of the document to delete.
            workspace_id: Optional workspace UUID for scoping.
            ctx: Optional SecurityContext to enforce ownership-based deletion rules.

        Raises:
            DocumentNotFoundError: If the document does not exist in scope.
            DocumentPermissionDeniedError: If the caller does not have permission to delete.
            DocumentPersistenceError: If deleting the database record fails.
            DocumentStorageError: If removing the file from storage fails.
        """
        if ctx is not None:
            if workspace_id is not _UNSET and workspace_id != ctx.workspace_id:
                raise DocumentPermissionDeniedError(
                    "Inconsistent workspace context supplied for document deletion."
                )
            effective_ws_id = ctx.workspace_id
        else:
            if workspace_id is _UNSET:
                effective_ws_id = DEFAULT_WORKSPACE_ID
            elif workspace_id is None:
                raise DocumentValidationError("workspace_id is required to delete a document.")
            else:
                effective_ws_id = workspace_id
        bind = self.db.get_bind()
        is_pg = bool(bind is not None and bind.dialect.name == "postgresql")
        stmt = sa.select(Document).where(
            Document.id == document_id,
            Document.workspace_id == effective_ws_id,
        )
        if is_pg:
            # Lock Document BEFORE IngestionJob to preserve global deadlock-free lock ordering.
            stmt = stmt.with_for_update()
        document = self.db.execute(stmt).scalar_one_or_none()
        if document is None:
            raise DocumentNotFoundError(f"Document with ID '{document_id}' not found.")

        if ctx is not None:
            if not ctx.can_delete_document(document.created_by_user_id):
                raise DocumentPermissionDeniedError(
                    f"User '{ctx.user_id}' with role '{ctx.role}' does not have permission to delete "
                    f"document '{document_id}' created by '{document.created_by_user_id}'."
                )

        storage_key = document.storage_key

        # 1. Fence any active durable ingestion job and delete document atomically
        try:
            has_jobs_table = bool(bind is not None and sa.inspect(bind).has_table("ingestion_jobs"))
            if has_jobs_table:
                queue_svc = IngestionJobQueueService(self.db)
                active_job = queue_svc.get_active_job_for_document(
                    document.id,
                    workspace_id=effective_ws_id,
                )
                if active_job is not None:
                    queue_svc.cancel_job(
                        active_job.id,
                        workspace_id=effective_ws_id,
                        error_code="document_deleted",
                        allow_running=True,
                        commit=False,
                    )
                self.db.execute(
                    sa.delete(IngestionJob).where(
                        IngestionJob.document_id == document.id,
                        IngestionJob.workspace_id == effective_ws_id,
                    )
                )

            self.db.delete(document)
            self.db.commit()
        except Exception as db_err:
            try:
                self.db.rollback()
            except Exception:
                pass
            raise DocumentPersistenceError(
                f"Failed to delete database record for document '{document_id}': {db_err}"
            ) from db_err

        # 2. Delete file from storage ONLY after database commit succeeded
        try:
            self.storage.delete(storage_key)
        except StorageFileNotFoundError:
            # File was already missing; treat deletion as idempotent
            pass
        except StorageError as storage_err:
            logger.error(
                "Document record '%s' was deleted, but storage deletion of key '%s' failed: %s",
                document_id,
                storage_key,
                storage_err,
            )
            raise DocumentStorageError(
                f"Document record '{document_id}' was removed, but failed to delete file from storage: {storage_err}"
            ) from storage_err

    def reconcile_orphan_files(
        self,
        *,
        min_age_seconds: float | None = None,
        now_ts: float | None = None,
        limit: int = 100,
    ) -> list[str]:
        """Safely remove aged unreferenced files inside managed storage root.

        Protects concurrent in-flight uploads via `_ACTIVE_UPLOAD_KEYS` and
        `min_age_seconds`, and verifies candidate keys against committed `documents.storage_key`.
        """
        list_fn = getattr(self.storage, "list_managed_files", None)
        if not callable(list_fn):
            return []

        threshold_age = (
            float(min_age_seconds)
            if min_age_seconds is not None
            else float(self.settings.INGESTION_ORPHAN_MIN_AGE_SECONDS)
        )
        current_ts = float(now_ts) if now_ts is not None else time.time()
        with _ACTIVE_UPLOAD_LOCK:
            active_keys = set(_ACTIVE_UPLOAD_KEYS)

        candidates: list[str] = []
        for key_name, mtime in list_fn():
            if key_name in active_keys:
                continue
            if (current_ts - mtime) >= threshold_age:
                candidates.append(key_name)
                if len(candidates) >= max(1, int(limit)):
                    break

        if not candidates:
            return []

        referenced = set(
            self.db.execute(
                sa.select(Document.storage_key).where(Document.storage_key.in_(candidates))
            )
            .scalars()
            .all()
        )
        deleted_keys: list[str] = []
        for orphan_key in candidates:
            if orphan_key in referenced:
                continue
            try:
                self.storage.delete(orphan_key)
                deleted_keys.append(orphan_key)
            except StorageFileNotFoundError:
                continue
            except StorageError as exc:
                logger.warning("Failed to remove orphan storage file '%s': %s", orphan_key, exc)
        return deleted_keys
