"""SQLAlchemy persistence models for EvidenceDesk."""

from app.models.api_key import APIKey
from app.models.audit_log import AuditLog
from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.embedding import ChunkEmbedding
from app.models.evaluation import EvaluationResult, EvaluationRun, EvaluationRunStatus
from app.models.ingestion_job import (
    ACTIVE_JOB_STATUSES,
    TERMINAL_JOB_STATUSES,
    IngestionJob,
    IngestionJobStatus,
)
from app.models.user import DEFAULT_SYSTEM_USER_ID, User
from app.models.workspace import DEFAULT_WORKSPACE_ID, Workspace, WorkspaceMember, WorkspaceRole

__all__ = [
    "ACTIVE_JOB_STATUSES",
    "APIKey",
    "AuditLog",
    "Chunk",
    "ChunkEmbedding",
    "DEFAULT_SYSTEM_USER_ID",
    "DEFAULT_WORKSPACE_ID",
    "Document",
    "DocumentStatus",
    "EvaluationResult",
    "EvaluationRun",
    "EvaluationRunStatus",
    "IngestionJob",
    "IngestionJobStatus",
    "TERMINAL_JOB_STATUSES",
    "User",
    "Workspace",
    "WorkspaceMember",
    "WorkspaceRole",
]
