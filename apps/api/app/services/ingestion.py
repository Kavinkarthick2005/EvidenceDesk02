"""Ingestion pipeline orchestration service.

Coordinates the end-to-end ingestion lifecycle for documents:
1. Storage retrieval (or direct content resolution).
2. Format-aware text extraction (ExtractionService).
3. Structure-aware token windowing and chunking (StructureAwareChunker).
4. In-memory batch vector generation (EmbeddingService).
5. Coordinated atomic persistence of chunks, embeddings, and READY status.
6. Safe lifecycle status management:
   - First-time ingestion failures mark document FAILED with 0 chunks/embeddings.
   - Reprocessing failures on pre-existing READY documents preserve the prior
     committed chunks and embeddings and maintain READY status.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
from typing import Any
import uuid

import sqlalchemy as sa
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.chunking.exceptions import ChunkingError
from app.chunking.models import ChunkingConfig
from app.chunking.service import StructureAwareChunker
from app.core.config import Settings, get_settings
from app.embeddings.exceptions import EmbeddingError
from app.extraction.exceptions import ExtractionError
from app.extraction.service import ExtractionService, get_extraction_service
from app.models.chunk import Chunk as ChunkModel
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.models.ingestion_job import ACTIVE_JOB_STATUSES, IngestionJob
from app.services.chunk import ChunkPersistenceService
from app.services.embedding import EmbeddingService
from app.services.exceptions import (
    ChunkPersistenceError,
    ChunkValidationError,
    DocumentBusyError,
    DocumentNotFoundError,
    EmptyChunkSetError,
    IngestionChunkingError,
    IngestionExtractionError,
    IngestionPersistenceError,
    StaleJobRecoveryError,
)
from app.storage import get_storage_service
from app.storage.exceptions import StorageError, StorageFileNotFoundError
from app.storage.interface import StorageService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    """Summary result returned upon successful document ingestion."""

    document_id: uuid.UUID
    status: DocumentStatus
    chunk_count: int
    total_tokens: int
    chunks: list[ChunkModel]
    embeddings: list[ChunkEmbedding] = field(default_factory=list)


class IngestionService:
    """Orchestrates end-to-end ingestion from document bytes to persisted chunks and embeddings."""

    def __init__(
        self,
        db: Session,
        storage: StorageService | None = None,
        extraction_service: ExtractionService | None = None,
        chunker: StructureAwareChunker | None = None,
        chunk_persistence: ChunkPersistenceService | None = None,
        embedding_service: EmbeddingService | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize IngestionService with dependencies.

        Args:
            db: Scoped SQLAlchemy database session.
            storage: Optional storage service implementation; defaults to configured singleton.
            extraction_service: Optional extraction service; defaults to shared singleton.
            chunker: Optional structure-aware chunker; defaults to standard instance.
            chunk_persistence: Optional chunk persistence service; defaults to instance bound to db.
            embedding_service: Optional embedding service; defaults to instance bound to db.
            settings: Optional application settings.
        """
        self.db = db
        self.settings = settings or get_settings()
        self.storage = storage or get_storage_service(self.settings)
        self.extraction_service = extraction_service or get_extraction_service()
        self.chunker = chunker or StructureAwareChunker()
        self.chunk_persistence = chunk_persistence or ChunkPersistenceService(db)
        self.embedding_service = embedding_service or EmbeddingService(db, settings=self.settings)

    def _normalize_uuid(self, document_id: Any) -> uuid.UUID:
        """Validate and convert an input into a uuid.UUID instance."""
        if isinstance(document_id, uuid.UUID):
            return document_id
        try:
            return uuid.UUID(str(document_id))
        except (ValueError, TypeError) as err:
            raise DocumentNotFoundError(f"Invalid document UUID: '{document_id}'") from err

    def _mark_status(
        self,
        document: Document,
        status: DocumentStatus,
        swallow_errors: bool = False,
        expected_updated_at: datetime | None = None,
    ) -> None:
        """Safely transition document lifecycle status in the database.

        Args:
            document: Target Document model instance.
            status: New DocumentStatus to assign.
            swallow_errors: If True, logs database errors without raising. Used during
                error-handling paths (marking FAILED/restoring READY) to avoid masking the primary exception.
                If False (default), raises IngestionPersistenceError on commit failure.
            expected_updated_at: Optional timestamp fence for CAS ownership verification.
                If provided, verifies that updated_at matches expected_updated_at to prevent
                an expired worker from overwriting a newer worker's lease.

        Raises:
            IngestionPersistenceError: If database commit fails or lease was superseded.
        """
        is_pg = bool(self.db.bind and self.db.bind.dialect.name == "postgresql")
        if is_pg and expected_updated_at is not None:
            try:
                stmt = (
                    sa.update(Document)
                    .where(
                        Document.id == document.id,
                        Document.workspace_id == document.workspace_id,
                        Document.status == DocumentStatus.PROCESSING,
                        Document.updated_at == expected_updated_at,
                    )
                    .values(
                        status=status,
                        updated_at=sa.func.now(),
                    )
                    .returning(Document.id)
                )
                res = self.db.execute(stmt).scalar_one_or_none()
                if res is None:
                    raise IngestionPersistenceError(
                        f"Worker lease expired or superseded for document '{document.id}'. "
                        f"Final status transition to '{status.value}' aborted to prevent overwriting active lease."
                    )
                self.db.commit()
                self.db.refresh(document)
                return
            except OperationalError as conn_err:
                self.db.rollback()
                logger.error(
                    "Database commit failed with ambiguous operational error while setting document '%s' to %s: %s",
                    document.id, status.value, conn_err,
                )
                if not swallow_errors:
                    raise IngestionPersistenceError(f"Database operational error: {conn_err}") from conn_err
            except IngestionPersistenceError:
                self.db.rollback()
                if not swallow_errors:
                    raise
            except Exception as err:
                self.db.rollback()
                logger.error("Failed to transition document '%s' to %s status: %s", document.id, status.value, err)
                if not swallow_errors:
                    raise IngestionPersistenceError(f"Failed to transition document '{document.id}': {err}") from err
            return

        try:
            document.status = status
            self.db.commit()
            self.db.refresh(document)
        except OperationalError as conn_err:
            try:
                self.db.rollback()
            except Exception:
                pass
            logger.error(
                "Database commit failed with ambiguous operational error while setting document '%s' to %s status: %s",
                document.id,
                status.value,
                conn_err,
            )
            if not swallow_errors:
                raise IngestionPersistenceError(
                    f"Database commit failed with ambiguous connection error while setting document "
                    f"'{document.id}' to {status.value} status: {conn_err}. "
                    f"The transaction outcome is ambiguous and changes may have been committed."
                ) from conn_err
        except Exception as err:
            try:
                self.db.rollback()
            except Exception:
                pass
            logger.error(
                "Failed to transition document '%s' to %s status: %s",
                document.id,
                status.value,
                err,
            )
            if not swallow_errors:
                raise IngestionPersistenceError(
                    f"Failed to transition document '{document.id}' to {status.value} status: {err}"
                ) from err

    def _handle_failure(
        self,
        document: Document,
        initial_status: DocumentStatus,
        original_err: Exception,
        expected_updated_at: datetime | None = None,
    ) -> None:
        """Safely restore or transition document status after an ingestion failure.

        Rules:
        - If initial_status was READY (reprocessing attempt):
          Preserve the last successfully indexed state by restoring document status to READY.
        - If initial_status was not READY (first-time ingestion or retrying a FAILED document):
          Transition document status to FAILED.
        - Catches and logs any secondary commit errors without masking the primary exception.
        - If expected_updated_at is supplied, checks that the worker lease was not superseded.
        """
        target_status = DocumentStatus.READY if initial_status == DocumentStatus.READY else DocumentStatus.FAILED
        try:
            self.db.rollback()
        except Exception:
            pass

        is_pg = bool(self.db.bind and self.db.bind.dialect.name == "postgresql")
        if is_pg and expected_updated_at is not None:
            try:
                stmt = (
                    sa.update(Document)
                    .where(
                        Document.id == document.id,
                        Document.workspace_id == document.workspace_id,
                        Document.status == DocumentStatus.PROCESSING,
                        Document.updated_at == expected_updated_at,
                    )
                    .values(
                        status=target_status,
                        updated_at=sa.func.now(),
                    )
                    .returning(Document.id)
                )
                res = self.db.execute(stmt).scalar_one_or_none()
                if res is None:
                    self.db.rollback()
                    logger.warning(
                        "Worker lease expired or superseded for document '%s'; skipping failure status transition.",
                        document.id,
                    )
                    return
                self.db.commit()
                self.db.refresh(document)
                return
            except Exception as secondary_err:
                try:
                    self.db.rollback()
                except Exception:
                    pass
                logger.error(
                    "Failed to record target status '%s' for document '%s' after primary failure (%s): %s",
                    target_status.value,
                    document.id,
                    original_err,
                    secondary_err,
                )
                return

        try:
            document.status = target_status
            self.db.commit()
            self.db.refresh(document)
        except Exception as secondary_err:
            try:
                self.db.rollback()
            except Exception:
                pass
            logger.error(
                "Failed to record target status '%s' for document '%s' after primary failure (%s): %s",
                target_status.value,
                document.id,
                original_err,
                secondary_err,
            )

    def claim_document_for_processing(
        self,
        document_id: uuid.UUID | str,
        lease_timeout_seconds: float = 600.0,
        force: bool = False,
        workspace_id: uuid.UUID | str | None = None,
    ) -> Document:
        """Atomically claim a document for processing with lease timeout protection.

        Uses conditional SQL UPDATE to prevent duplicate processing claims:
        - If document is in UPLOADED or FAILED status: claim is granted.
        - If document is in PROCESSING status and updated_at < now() - lease_timeout:
          prior lease has expired (stale job); claim is granted.
        - If document is in READY status: claim is granted if force=True (reprocessing).
        - If document is in PROCESSING status and lease is active:
          raises DocumentBusyError.

        Args:
            document_id: Target document UUID.
            lease_timeout_seconds: Timeout in seconds before a PROCESSING lease is considered stale.
            force: Allow claiming a READY document for reprocessing.
            workspace_id: Optional owning workspace UUID to enforce strict tenant isolation.

        Returns:
            The claimed Document instance with status set to PROCESSING.

        Raises:
            DocumentNotFoundError: If the document UUID does not exist in scope.
            DocumentBusyError: If the document is currently claimed by another active worker.
            IngestionPersistenceError: If workspace ownership is missing or DB update fails.
        """
        doc_uuid = self._normalize_uuid(document_id)
        if workspace_id is not None:
            ws_uuid = self._normalize_uuid(workspace_id)
            document = self.db.execute(
                sa.select(Document).where(
                    Document.id == doc_uuid,
                    Document.workspace_id == ws_uuid,
                )
            ).scalar_one_or_none()
        else:
            document = self.db.get(Document, doc_uuid)

        if document is None:
            raise DocumentNotFoundError(f"Document with ID '{doc_uuid}' not found.")

        doc_ws_id = getattr(document, "workspace_id", None)
        if doc_ws_id is None:
            raise IngestionPersistenceError(
                f"Document '{doc_uuid}' lacks workspace ownership; failing closed."
            )

        now_utc = datetime.now(timezone.utc)
        lease_cutoff = now_utc - timedelta(seconds=lease_timeout_seconds)

        if document.status == DocumentStatus.PROCESSING:
            doc_updated = document.updated_at
            if doc_updated is not None:
                if doc_updated.tzinfo is None:
                    doc_updated = doc_updated.replace(tzinfo=timezone.utc)
                if doc_updated >= lease_cutoff and not force:
                    raise DocumentBusyError(
                        f"Document '{doc_uuid}' is currently being processed by another worker (lease active)."
                    )

        allowed_statuses = ["uploaded", "failed"]
        if force or document.status == DocumentStatus.READY:
            allowed_statuses.append("ready")

        stmt = (
            sa.update(Document)
            .where(
                Document.id == doc_uuid,
                Document.workspace_id == doc_ws_id,
                sa.or_(
                    Document.status.in_(allowed_statuses),
                    sa.and_(
                        Document.status == DocumentStatus.PROCESSING,
                        Document.updated_at < lease_cutoff,
                    ),
                ),
            )
            .values(
                status=DocumentStatus.PROCESSING,
                updated_at=sa.func.now(),
            )
            .returning(Document.id)
        )
        try:
            claimed_id = self.db.execute(stmt).scalar_one_or_none()
            if claimed_id is None:
                self.db.refresh(document)
                if document.status == DocumentStatus.PROCESSING and not force:
                    raise DocumentBusyError(
                        f"Document '{doc_uuid}' is currently being processed by another worker."
                    )
                elif document.status == DocumentStatus.READY and not force:
                    raise DocumentBusyError(
                        f"Document '{doc_uuid}' is already in 'ready' status. Set force=True to reprocess."
                    )
                else:
                    raise DocumentBusyError(
                        f"Document '{doc_uuid}' cannot be claimed for processing in status '{document.status}'."
                    )
            self._mark_status(document, DocumentStatus.PROCESSING)
            return document
        except (DocumentBusyError, IngestionPersistenceError):
            raise
        except Exception as err:
            self.db.rollback()
            raise IngestionPersistenceError(f"Unexpected error while claiming document '{doc_uuid}': {err}") from err

    def recover_stale_jobs(
        self,
        lease_timeout_seconds: float = 600.0,
        target_status: DocumentStatus = DocumentStatus.FAILED,
        workspace_id: uuid.UUID | None = None,
    ) -> list[uuid.UUID]:
        """Safely find and recover stale jobs where processing leases have expired.

        Guarantees that active jobs (whose lease is still within timeout) are NEVER
        overwritten. Only jobs whose updated_at timestamp is older than lease_cutoff
        are transitioned to target_status.

        Returns:
            List of recovered document UUIDs.
        """
        if lease_timeout_seconds <= 0:
            raise StaleJobRecoveryError(
                f"lease_timeout_seconds must be positive, got {lease_timeout_seconds}."
            )

        now_utc = datetime.now(timezone.utc)
        lease_cutoff = now_utc - timedelta(seconds=lease_timeout_seconds)

        stmt = (
            sa.update(Document)
            .where(
                Document.status == DocumentStatus.PROCESSING,
                Document.updated_at < lease_cutoff,
            )
            .values(
                status=target_status,
                updated_at=sa.func.now(),
            )
            .returning(Document.id)
        )
        if sa.inspect(self.db.get_bind()).has_table("ingestion_jobs"):
            stmt = stmt.where(
                ~sa.exists().where(
                    IngestionJob.document_id == Document.id,
                    IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
                )
            )
        if workspace_id is not None:
            stmt = stmt.where(Document.workspace_id == workspace_id)
        try:
            recovered_ids = list(self.db.execute(stmt).scalars().all())
            if recovered_ids:
                self.db.commit()
                logger.warning(
                    "Recovered %d stale processing jobs older than %ss: %s",
                    len(recovered_ids),
                    lease_timeout_seconds,
                    recovered_ids,
                )
            return recovered_ids
        except Exception as err:
            self.db.rollback()
            logger.error("Failed to recover stale jobs: %s", err)
            raise StaleJobRecoveryError(f"Failed to recover stale jobs: {err}") from err

    def ingest_document(
        self,
        document_id: uuid.UUID | str,
        content: bytes | None = None,
        config: ChunkingConfig | None = None,
        lease_timeout_seconds: float = 600.0,
        workspace_id: uuid.UUID | str | None = None,
    ) -> IngestionResult:
        """Run the end-to-end extraction, chunking, embedding, and coordinated persistence pipeline.

        Args:
            document_id: Target Document UUID.
            content: Optional raw document bytes. If omitted, bytes are read from storage.
            config: Optional ChunkingConfig override for token limits and overlap.
            lease_timeout_seconds: Timeout for active processing leases (default 600s).
            workspace_id: Optional owning workspace UUID to enforce strict tenant isolation.

        Returns:
            IngestionResult containing document ID, final status, chunk count, and persisted chunks/embeddings.

        Raises:
            DocumentNotFoundError: If the document or its storage file does not exist in scope.
            DocumentBusyError: If the document is currently claimed by another active worker.
            IngestionExtractionError: If text or structure extraction fails.
            IngestionChunkingError: If partitioning into chunks fails.
            IngestionPersistenceError: If database persistence or embedding generation fails.
        """
        doc_uuid = self._normalize_uuid(document_id)
        if workspace_id is not None:
            ws_uuid = self._normalize_uuid(workspace_id)
            document = self.db.execute(
                sa.select(Document).where(
                    Document.id == doc_uuid,
                    Document.workspace_id == ws_uuid,
                )
            ).scalar_one_or_none()
        else:
            document = self.db.get(Document, doc_uuid)

        if document is None:
            raise DocumentNotFoundError(f"Document with ID '{doc_uuid}' not found.")

        doc_workspace_id = getattr(document, "workspace_id", None)
        if doc_workspace_id is None:
            raise IngestionPersistenceError(
                f"Document '{doc_uuid}' lacks workspace ownership; failing closed."
            )

        # Refuse legacy direct ingestion if an active durable ingestion job owns this document.
        if sa.inspect(self.db.get_bind()).has_table("ingestion_jobs"):
            has_active_job = self.db.execute(
                sa.select(
                    sa.exists().where(
                        IngestionJob.document_id == doc_uuid,
                        IngestionJob.workspace_id == doc_workspace_id,
                        IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
                    )
                )
            ).scalar_one()
            if has_active_job:
                raise DocumentBusyError(
                    f"Document '{doc_uuid}' is governed by an active durable ingestion job."
                )

        # Check if already PROCESSING with active lease to prevent concurrent worker execution
        if document.status == DocumentStatus.PROCESSING:
            now_utc = datetime.now(timezone.utc)
            lease_cutoff = now_utc - timedelta(seconds=lease_timeout_seconds)
            doc_updated = document.updated_at
            if doc_updated is not None:
                if doc_updated.tzinfo is None:
                    doc_updated = doc_updated.replace(tzinfo=timezone.utc)
                if doc_updated >= lease_cutoff:
                    raise DocumentBusyError(
                        f"Document '{doc_uuid}' is currently being processed by another worker (lease active)."
                    )

        # Record initial status before transitioning to PROCESSING for failure recovery semantics
        initial_status = document.status

        # 1. Atomically claim document for processing with lease protection
        claimed_doc = self.claim_document_for_processing(
            doc_uuid,
            lease_timeout_seconds=lease_timeout_seconds,
            force=(initial_status == DocumentStatus.READY),
            workspace_id=doc_workspace_id,
        )
        claim_timestamp = claimed_doc.updated_at
        document = claimed_doc

        # 2. Resolve content bytes (from parameter or storage)
        if content is None:
            try:
                content = self.storage.read(document.storage_key)
            except StorageFileNotFoundError as err:
                self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
                raise DocumentNotFoundError(
                    f"Underlying storage file for document '{doc_uuid}' was not found: {err}"
                ) from err
            except StorageError as err:
                self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
                raise IngestionExtractionError(
                    f"Failed to read stored file content for document '{doc_uuid}': {err}"
                ) from err

        if not isinstance(content, (bytes, bytearray)) or len(content) == 0:
            empty_err = IngestionExtractionError(f"Document content for '{doc_uuid}' is empty (0 bytes) or invalid.")
            self._handle_failure(document, initial_status, empty_err, expected_updated_at=claim_timestamp)
            raise empty_err

        # 3. Extraction phase
        try:
            extraction_result = self.extraction_service.extract(
                content=content,
                content_type=document.content_type,
                filename=document.original_filename,
            )
        except ExtractionError as err:
            self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
            raise IngestionExtractionError(
                f"Extraction failed for document '{doc_uuid}': {err}"
            ) from err
        except Exception as err:
            self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
            raise IngestionExtractionError(
                f"Unexpected extraction failure for document '{doc_uuid}': {err}"
            ) from err

        # 4. Chunking phase
        try:
            chunking_result = self.chunker.chunk(
                extraction_result,
                document_id=doc_uuid,
                config=config,
            )
        except ChunkingError as err:
            self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
            raise IngestionChunkingError(
                f"Chunking failed for document '{doc_uuid}': {err}"
            ) from err
        except Exception as err:
            self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
            raise IngestionChunkingError(
                f"Unexpected chunking failure for document '{doc_uuid}': {err}"
            ) from err

        # 5. In-Memory Embedding Phase (Pure compute, zero DB modifications)
        try:
            chunk_texts = [c.text for c in chunking_result.chunks]
            embedding_vectors = self.embedding_service.generate_embeddings(chunk_texts)
        except EmbeddingError as err:
            self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
            raise IngestionPersistenceError(
                f"Embedding generation failed for document '{doc_uuid}': {err}"
            ) from err
        except Exception as err:
            self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
            raise IngestionPersistenceError(
                f"Unexpected embedding inference failure for document '{doc_uuid}': {err}"
            ) from err

        # 6. Combined Atomic Persistence Phase (Chunks + Embeddings + READY)
        try:
            persisted_chunks = self.chunk_persistence.store_chunks(
                document_id=doc_uuid,
                chunks=chunking_result,
                replace=True,
                commit=False,
                workspace_id=doc_workspace_id,
            )
            persisted_embeddings = self.embedding_service.store_embeddings(
                document_id=doc_uuid,
                chunks=persisted_chunks,
                vectors=embedding_vectors,
                commit=False,
                workspace_id=doc_workspace_id,
            )
            self._mark_status(document, DocumentStatus.READY, expected_updated_at=claim_timestamp)
        except IngestionPersistenceError:
            # Pre-formatted commit failure with ambiguous outcome from _mark_status
            raise
        except (ChunkValidationError, ChunkPersistenceError, EmptyChunkSetError) as err:
            self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
            raise IngestionPersistenceError(
                f"Persistence failed for document '{doc_uuid}': {err}"
            ) from err
        except Exception as err:
            self._handle_failure(document, initial_status, err, expected_updated_at=claim_timestamp)
            raise IngestionPersistenceError(
                f"Unexpected persistence failure for document '{doc_uuid}': {err}"
            ) from err

        total_tokens = sum(c.token_count for c in persisted_chunks)
        return IngestionResult(
            document_id=doc_uuid,
            status=DocumentStatus.READY,
            chunk_count=len(persisted_chunks),
            total_tokens=total_tokens,
            chunks=persisted_chunks,
            embeddings=persisted_embeddings,
        )
