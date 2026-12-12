"""SecurityContext and auth schemas for tenant-isolated request execution."""

from datetime import datetime
import re
from typing import Any
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.auth.permissions import WorkspaceRole

WORKSPACE_SLUG_REGEX = re.compile(r"^[a-z0-9](?:[a-z0-9-]{1,98}[a-z0-9])?$")


class SecurityContext(BaseModel):
    """Immutable security context derived from validated credentials for request authorization."""

    user_id: uuid.UUID
    workspace_id: uuid.UUID
    role: str
    effective_scopes: list[str]
    is_superuser: bool = False
    api_key_id: uuid.UUID | None = None
    is_legacy_static: bool = False

    model_config = ConfigDict(frozen=True)

    def has_scope(self, scope: str) -> bool:
        """Check if security context has the required effective permission scope.

        Note: Workspace-bound credentials never bypass explicit key scopes via is_superuser.
        """
        return scope in self.effective_scopes

    def can_delete_document(self, document_creator_id: uuid.UUID | None) -> bool:
        """Enforce document deletion ownership rules:

        - Global system admins (is_superuser with system:admin scope) can delete.
        - Workspace owners and admins can delete any document in the workspace.
        - Members can only delete documents they personally created.
        - Viewers can never delete documents.
        """
        if self.role in (WorkspaceRole.OWNER.value, WorkspaceRole.ADMIN.value):
            return True
        if self.is_superuser and "system:admin" in self.effective_scopes:
            return True
        if self.role == WorkspaceRole.MEMBER.value:
            return document_creator_id is not None and document_creator_id == self.user_id
        return False


class APIKeyCreateRequest(BaseModel):
    """Payload to create a new workspace-scoped API key."""

    name: str = Field(..., min_length=1, max_length=100, description="Descriptive label for the key.")
    scopes: list[str] = Field(
        default=["documents:read", "documents:write", "qa:answer"],
        min_length=1,
        description="Requested scopes for the key (must not exceed caller or target role permissions).",
    )
    user_id: uuid.UUID | None = Field(
        default=None,
        description="Optional target workspace member user ID (defaults to caller).",
    )
    expires_at: datetime | None = Field(default=None, description="Optional timezone-aware ISO timestamp when the key expires.")

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("API key name cannot be empty or whitespace-only.")
        return stripped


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


class APIKeyRotateRequest(BaseModel):
    """Payload to atomically rotate an active API key."""

    name: str | None = Field(default=None, min_length=1, max_length=100)
    grace_period_seconds: int = Field(
        default=0,
        ge=0,
        description="Optional bounded grace period in seconds before revoking the prior key.",
    )
    expires_at: datetime | None = Field(
        default=None,
        description="Optional replacement expiration (must satisfy configured TTL policy).",
    )


class APIKeyMetadataResponse(BaseModel):
    """Non-secret API key metadata returned by listing and revocation endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    key_prefix: str
    name: str
    user_id: uuid.UUID
    workspace_id: uuid.UUID
    scopes: list[str]
    is_active: bool
    expires_at: datetime | None = None
    last_used_at: datetime | None = None
    replaced_by_key_id: uuid.UUID | None = None
    created_at: datetime


class APIKeyListResponse(BaseModel):
    """Paginated API key metadata list."""

    items: list[APIKeyMetadataResponse]
    total: int
    skip: int = 0
    limit: int = 50


class WorkspaceCreateRequest(BaseModel):
    """Payload to create a new isolated tenant workspace."""

    name: str = Field(..., min_length=1, max_length=255)
    slug: str = Field(..., min_length=3, max_length=100)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Workspace name cannot be empty.")
        return stripped

    @field_validator("slug")
    @classmethod
    def validate_slug(cls, v: str) -> str:
        normalized = v.strip().lower()
        if not WORKSPACE_SLUG_REGEX.match(normalized):
            raise ValueError(
                "Workspace slug must be 3-100 lowercase alphanumeric characters or hyphens, "
                "starting and ending with alphanumeric characters."
            )
        return normalized


class WorkspaceUpdateRequest(BaseModel):
    """Payload to update workspace metadata or active status."""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    is_active: bool | None = Field(default=None)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str | None) -> str | None:
        if v is not None:
            stripped = v.strip()
            if not stripped:
                raise ValueError("Workspace name cannot be empty.")
            return stripped
        return v


class WorkspaceResponse(BaseModel):
    """Workspace representation."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    slug: str
    created_by_user_id: uuid.UUID | None = None
    is_active: bool
    created_at: datetime
    updated_at: datetime


class WorkspaceListResponse(BaseModel):
    """Paginated workspace list."""

    items: list[WorkspaceResponse]
    total: int
    skip: int = 0
    limit: int = 50


class WorkspaceMemberAddRequest(BaseModel):
    """Payload to add an existing provisioned user to a workspace."""

    user_id: uuid.UUID
    role: WorkspaceRole = Field(default=WorkspaceRole.MEMBER)


class WorkspaceMemberUpdateRequest(BaseModel):
    """Payload to update a workspace member's role or active status."""

    role: WorkspaceRole | None = Field(default=None)
    is_active: bool | None = Field(default=None)


class WorkspaceMemberResponse(BaseModel):
    """Workspace membership representation without cross-tenant email leakage."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    role: str
    is_active: bool
    created_at: datetime
    updated_at: datetime


class WorkspaceMemberListResponse(BaseModel):
    """Paginated workspace members list."""

    items: list[WorkspaceMemberResponse]
    total: int
    skip: int = 0
    limit: int = 50


class AdminUserCreateRequest(BaseModel):
    """Superuser-only user provisioning payload (never grants global superuser via HTTP)."""

    email: str | None = Field(default=None, max_length=255)
    display_name: str = Field(..., min_length=1, max_length=255)

    @field_validator("display_name")
    @classmethod
    def validate_display_name(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Display name cannot be empty.")
        return stripped

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str | None) -> str | None:
        if v is not None:
            cleaned = v.strip().lower()
            if not cleaned or "@" not in cleaned or " " in cleaned:
                raise ValueError("Invalid email format.")
            return cleaned
        return v


class AdminUserResponse(BaseModel):
    """Provisioned user representation."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str | None = None
    display_name: str
    is_active: bool
    is_superuser: bool
    created_at: datetime
    updated_at: datetime


class AuditLogResponse(BaseModel):
    """Read-only administrative audit log entry."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID | None = None
    actor_user_id: uuid.UUID | None = None
    actor_api_key_id: uuid.UUID | None = None
    action: str
    target_type: str
    target_id: str | None = None
    outcome: str
    request_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class AuditLogListResponse(BaseModel):
    """Paginated audit log response."""

    items: list[AuditLogResponse]
    total: int
    skip: int = 0
    limit: int = 50

