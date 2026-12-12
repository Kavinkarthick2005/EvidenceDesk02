"""Pydantic schemas for Document and Ingestion Job API endpoints."""

from datetime import datetime
import uuid

from pydantic import BaseModel, ConfigDict, Field

from app.models.document import DocumentStatus
from app.models.ingestion_job import IngestionJobStatus


class DocumentResponse(BaseModel):
    """Document metadata response schema."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID = Field(description="Unique UUID identifier of the document")
    original_filename: str = Field(description="Original uploaded filename")
    content_type: str = Field(description="Normalized MIME media type")
    size_bytes: int = Field(description="File size in bytes")
    sha256: str = Field(description="SHA-256 checksum digest of the file contents")
    status: DocumentStatus = Field(description="Current processing lifecycle status")
    created_at: datetime = Field(description="Timestamp when the document was uploaded")
    updated_at: datetime = Field(description="Timestamp when the document record was last updated")
    workspace_id: uuid.UUID | None = Field(default=None, description="Workspace ID owning the document")
    created_by_user_id: uuid.UUID | None = Field(default=None, description="User ID who uploaded the document")


class DocumentListResponse(BaseModel):
    """Paginated document listing response."""

    items: list[DocumentResponse] = Field(description="List of document metadata items")
    total: int = Field(description="Total count of documents in the workspace matching filter")
    skip: int = Field(default=0, description="Offset pagination index")
    limit: int = Field(default=50, description="Maximum documents returned")


class DocumentDeleteResponse(BaseModel):
    """Response schema for successful document deletion."""

    id: uuid.UUID = Field(description="UUID identifier of the deleted document")
    status: str = Field(default="deleted", description="Deletion confirmation status")
    message: str = Field(
        default="Document deleted successfully",
        description="Human-readable status message",
    )


class IngestionJobPublicStatus(BaseModel):
    """Sanitized durable ingestion job state (never exposes attempt tokens or worker IDs)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID = Field(description="Durable ingestion job UUID")
    document_id: uuid.UUID = Field(description="Target document UUID")
    workspace_id: uuid.UUID = Field(description="Owning workspace UUID")
    status: IngestionJobStatus = Field(description="Durable job lifecycle status")
    attempt_count: int = Field(description="Execution attempts started so far")
    max_attempts: int = Field(description="Maximum retry attempts permitted")
    error_code: str | None = Field(default=None, description="Sanitized failure or cancellation code")
    next_run_at: datetime = Field(description="Earliest scheduled execution timestamp")
    created_at: datetime = Field(description="Job creation timestamp")
    started_at: datetime | None = Field(default=None, description="First claim timestamp")
    completed_at: datetime | None = Field(default=None, description="Terminal completion timestamp")


class DocumentIngestionStatusResponse(BaseModel):
    """Authorized workspace-scoped ingestion status view for a document."""

    document_id: uuid.UUID = Field(description="Document UUID")
    document_status: DocumentStatus = Field(description="Current document lifecycle status")
    job: IngestionJobPublicStatus | None = Field(
        default=None,
        description="Most recent durable ingestion job associated with this document",
    )
