"""SecurityContext and auth schemas for tenant-isolated request execution."""

from datetime import datetime
import uuid

from pydantic import BaseModel, ConfigDict, Field

from app.auth.permissions import WorkspaceRole


class SecurityContext(BaseModel):
    """Immutable security context derived from validated credentials for request authorization."""

    user_id: uuid.UUID
    workspace_id: uuid.UUID
    role: str
    effective_scopes: list[str]
    is_superuser: bool = False
    api_key_id: uuid.UUID | None = None

    model_config = ConfigDict(frozen=True)

    def has_scope(self, scope: str) -> bool:
        """Check if security context has the required permission scope."""
        if self.is_superuser:
            return True
        return scope in self.effective_scopes

    def can_delete_document(self, document_creator_id: uuid.UUID | None) -> bool:
        """Enforce document deletion ownership rules:

        - Superusers can delete.
        - Workspace owners and admins can delete any document in the workspace.
        - Members can only delete documents they personally created.
        - Viewers can never delete documents.
        """
        if self.is_superuser or self.role in (WorkspaceRole.OWNER.value, WorkspaceRole.ADMIN.value):
            return True
        if self.role == WorkspaceRole.MEMBER.value:
            return document_creator_id is not None and document_creator_id == self.user_id
        return False


class APIKeyCreateRequest(BaseModel):
    """Payload to create a new workspace-scoped API key."""

    name: str = Field(..., min_length=1, max_length=100, description="Descriptive label for the key.")
    scopes: list[str] = Field(
        default=["documents:read", "documents:write", "qa:answer"],
        description="Requested scopes for the key (subject to role capability intersection).",
    )
    expires_at: datetime | None = Field(default=None, description="Optional ISO timestamp when the key expires.")


class APIKeyCreateResponse(BaseModel):
    """Response returned upon API key creation containing the raw secret token exactly once."""

    id: uuid.UUID
    key: str = Field(..., description="Plaintext raw API key. Shown once; cannot be retrieved later.")
    key_prefix: str
    name: str
    user_id: uuid.UUID
    workspace_id: uuid.UUID
    scopes: list[str]
    created_at: datetime
    expires_at: datetime | None = None

