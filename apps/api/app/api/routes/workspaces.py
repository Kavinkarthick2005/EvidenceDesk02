"""Tenant workspace, membership, API-key, and audit-log management API routes."""

import uuid

from fastapi import APIRouter, Depends, Query, Response, status

from app.api.deps import get_tenant_service, require_db_credential
from app.auth.schemas import (
    APIKeyCreateRequest,
    APIKeyCreateResponse,
    APIKeyListResponse,
    APIKeyMetadataResponse,
    APIKeyRotateRequest,
    AuditLogListResponse,
    AuditLogResponse,
    SecurityContext,
    WorkspaceCreateRequest,
    WorkspaceListResponse,
    WorkspaceMemberAddRequest,
    WorkspaceMemberListResponse,
    WorkspaceMemberResponse,
    WorkspaceMemberUpdateRequest,
    WorkspaceResponse,
    WorkspaceUpdateRequest,
)
from app.services.tenant import TenantManagementService

router = APIRouter(
    prefix="/workspaces",
    tags=["Workspaces"],
    dependencies=[Depends(require_db_credential)],
)


# ----------------------------------------------------------------------
# Workspace endpoints
# ----------------------------------------------------------------------


@router.post(
    "",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an isolated workspace (global superuser only)",
)
def create_workspace(
    payload: WorkspaceCreateRequest,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> WorkspaceResponse:
    workspace = service.create_workspace(ctx, payload)
    return WorkspaceResponse.model_validate(workspace)


@router.get(
    "",
    response_model=WorkspaceListResponse,
    status_code=status.HTTP_200_OK,
    summary="List accessible workspaces",
)
def list_workspaces(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> WorkspaceListResponse:
    items, total = service.list_workspaces(ctx, skip=skip, limit=limit)
    return WorkspaceListResponse(
        items=[WorkspaceResponse.model_validate(item) for item in items],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.get(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_200_OK,
    summary="Get workspace metadata",
)
def get_workspace(
    workspace_id: uuid.UUID,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> WorkspaceResponse:
    workspace = service.get_workspace(ctx, workspace_id)
    return WorkspaceResponse.model_validate(workspace)


@router.patch(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_200_OK,
    summary="Update workspace metadata or active status",
)
def update_workspace(
    workspace_id: uuid.UUID,
    payload: WorkspaceUpdateRequest,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> WorkspaceResponse:
    workspace = service.update_workspace(ctx, workspace_id, payload)
    return WorkspaceResponse.model_validate(workspace)


# ----------------------------------------------------------------------
# Membership endpoints
# ----------------------------------------------------------------------


@router.get(
    "/{workspace_id}/members",
    response_model=WorkspaceMemberListResponse,
    status_code=status.HTTP_200_OK,
    summary="List workspace memberships",
)
def list_members(
    workspace_id: uuid.UUID,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> WorkspaceMemberListResponse:
    items, total = service.list_members(ctx, workspace_id, skip=skip, limit=limit)
    return WorkspaceMemberListResponse(
        items=[WorkspaceMemberResponse.model_validate(item) for item in items],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.post(
    "/{workspace_id}/members",
    response_model=WorkspaceMemberResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Add an existing user to a workspace",
)
def add_member(
    workspace_id: uuid.UUID,
    payload: WorkspaceMemberAddRequest,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> WorkspaceMemberResponse:
    member = service.add_member(ctx, workspace_id, payload)
    return WorkspaceMemberResponse.model_validate(member)


@router.patch(
    "/{workspace_id}/members/{user_id}",
    response_model=WorkspaceMemberResponse,
    status_code=status.HTTP_200_OK,
    summary="Update workspace member role or active status",
)
def update_member(
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
    payload: WorkspaceMemberUpdateRequest,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> WorkspaceMemberResponse:
    member = service.update_member(ctx, workspace_id, user_id, payload)
    return WorkspaceMemberResponse.model_validate(member)


@router.delete(
    "/{workspace_id}/members/{user_id}",
    response_model=WorkspaceMemberResponse,
    status_code=status.HTTP_200_OK,
    summary="Soft-revoke a workspace membership and revoke its workspace API keys",
)
def revoke_member(
    workspace_id: uuid.UUID,
    user_id: uuid.UUID,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> WorkspaceMemberResponse:
    member = service.revoke_member(ctx, workspace_id, user_id)
    return WorkspaceMemberResponse.model_validate(member)


# ----------------------------------------------------------------------
# API-key lifecycle endpoints
# ----------------------------------------------------------------------


@router.post(
    "/{workspace_id}/api-keys",
    response_model=APIKeyCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Issue a new workspace-scoped API key (secret returned once)",
)
def create_api_key(
    workspace_id: uuid.UUID,
    payload: APIKeyCreateRequest,
    response: Response,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> APIKeyCreateResponse:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return service.create_api_key(ctx, workspace_id, payload)


@router.get(
    "/{workspace_id}/api-keys",
    response_model=APIKeyListResponse,
    status_code=status.HTTP_200_OK,
    summary="List non-secret API key metadata for a workspace",
)
def list_api_keys(
    workspace_id: uuid.UUID,
    user_id: uuid.UUID | None = Query(default=None),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> APIKeyListResponse:
    items, total = service.list_api_keys(ctx, workspace_id, user_id=user_id, skip=skip, limit=limit)
    return APIKeyListResponse(
        items=[APIKeyMetadataResponse.model_validate(item) for item in items],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.delete(
    "/{workspace_id}/api-keys/{key_id}",
    response_model=APIKeyMetadataResponse,
    status_code=status.HTTP_200_OK,
    summary="Revoke an active API key",
)
def revoke_api_key(
    workspace_id: uuid.UUID,
    key_id: uuid.UUID,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> APIKeyMetadataResponse:
    key_obj = service.revoke_api_key(ctx, workspace_id, key_id)
    return APIKeyMetadataResponse.model_validate(key_obj)


@router.post(
    "/{workspace_id}/api-keys/{key_id}/rotate",
    response_model=APIKeyCreateResponse,
    status_code=status.HTTP_200_OK,
    summary="Atomically rotate an active API key (successor secret returned once)",
)
def rotate_api_key(
    workspace_id: uuid.UUID,
    key_id: uuid.UUID,
    payload: APIKeyRotateRequest,
    response: Response,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> APIKeyCreateResponse:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return service.rotate_api_key(ctx, workspace_id, key_id, payload)


# ----------------------------------------------------------------------
# Read-only workspace audit logs
# ----------------------------------------------------------------------


@router.get(
    "/{workspace_id}/audit-logs",
    response_model=AuditLogListResponse,
    status_code=status.HTTP_200_OK,
    summary="List read-only administrative audit logs scoped to a workspace",
)
def list_audit_logs(
    workspace_id: uuid.UUID,
    action: str | None = Query(default=None),
    outcome: str | None = Query(default=None),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> AuditLogListResponse:
    items, total = service.list_audit_logs(
        ctx,
        workspace_id,
        action=action,
        outcome=outcome,
        skip=skip,
        limit=limit,
    )
    return AuditLogListResponse(
        items=[AuditLogResponse.model_validate(item) for item in items],
        total=total,
        skip=skip,
        limit=limit,
    )
