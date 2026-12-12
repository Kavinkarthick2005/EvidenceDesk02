"""Global superuser administration API routes."""

from fastapi import APIRouter, Depends, status

from app.api.deps import get_tenant_service, require_db_credential
from app.auth.schemas import AdminUserCreateRequest, AdminUserResponse, SecurityContext
from app.services.tenant import TenantManagementService

router = APIRouter(
    prefix="/admin",
    tags=["Administration"],
    dependencies=[Depends(require_db_credential)],
)


@router.post(
    "/users",
    response_model=AdminUserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Provision a standard user identity (global superuser only)",
)
def create_user(
    payload: AdminUserCreateRequest,
    ctx: SecurityContext = Depends(require_db_credential),
    service: TenantManagementService = Depends(get_tenant_service),
) -> AdminUserResponse:
    user = service.create_user(ctx, payload)
    return AdminUserResponse.model_validate(user)
