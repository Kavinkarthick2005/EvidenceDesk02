"""Tenant, workspace membership, API-key lifecycle, and audit-log application services."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import uuid

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth.audit import record_audit_denial, record_audit_success
from app.auth.crypto import generate_api_key
from app.auth.permissions import (
    ROLE_RANK,
    Scope,
    WorkspaceRole,
    get_effective_scopes,
    get_role_ceiling,
)
from app.auth.schemas import (
    APIKeyCreateRequest,
    APIKeyCreateResponse,
    APIKeyRotateRequest,
    AdminUserCreateRequest,
    SecurityContext,
    WorkspaceCreateRequest,
    WorkspaceMemberAddRequest,
    WorkspaceMemberUpdateRequest,
    WorkspaceUpdateRequest,
)
from app.core.config import Settings
from app.models.api_key import APIKey
from app.models.audit_log import AuditLog
from app.models.user import User
from app.models.workspace import Workspace, WorkspaceMember
from app.services.exceptions import (
    APIKeyConflictError,
    APIKeyNotFoundError,
    MemberConflictError,
    MemberNotFoundError,
    TenantPermissionDeniedError,
    TenantValidationError,
    UserConflictError,
    WorkspaceConflictError,
    WorkspaceNotFoundError,
)

VALID_SCOPE_VALUES: frozenset[str] = frozenset(scope.value for scope in Scope)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise TenantValidationError("Timestamp must be timezone-aware (include UTC offset or 'Z').")
    return dt.astimezone(timezone.utc)


class TenantManagementService:
    """Domain service enforcing strict multi-tenant authorization, invariants, and audit logging."""

    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    @staticmethod
    def _is_global_system_admin(ctx: SecurityContext) -> bool:
        """Return True only when caller is an active global superuser holding 'system:admin' scope."""
        return (
            not ctx.is_legacy_static
            and ctx.is_superuser
            and Scope.SYSTEM_ADMIN.value in ctx.effective_scopes
        )

    def _deny(
        self,
        ctx: SecurityContext,
        *,
        audit_workspace_id: uuid.UUID | None,
        action: str,
        target_type: str,
        target_id: str | uuid.UUID | None,
        reason: str,
        exc: Exception,
        extra_details: dict[str, object] | None = None,
    ) -> None:
        details: dict[str, object] = {"reason": reason}
        if extra_details:
            details.update(extra_details)
        # Release any active row locks held by the caller session before writing
        # the denial log in an isolated session (prevents FK lock wait on workspaces).
        try:
            self.db.rollback()
        except Exception:
            pass
        record_audit_denial(
            self.db,
            workspace_id=audit_workspace_id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action=action,
            target_type=target_type,
            target_id=target_id,
            details=details,
        )
        raise exc

    def _assert_db_principal(self, ctx: SecurityContext, *, action: str, target_type: str) -> None:
        if ctx.is_legacy_static or ctx.user_id is None or ctx.workspace_id is None:
            self._deny(
                ctx,
                audit_workspace_id=None,
                action=action,
                target_type=target_type,
                target_id=None,
                reason="db_credential_required",
                exc=TenantPermissionDeniedError("Database-backed tenant credentials are required."),
            )

    def _require_workspace_and_scope(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        *,
        required_scope: Scope,
        action: str,
        target_type: str,
        target_id: str | uuid.UUID | None = None,
        lock_workspace: bool = False,
        require_active_workspace: bool = False,
    ) -> tuple[Workspace, WorkspaceMember | None]:
        """Verify workspace boundary, required scope, and caller membership before access."""
        self._assert_db_principal(ctx, action=action, target_type=target_type)
        is_sys_admin = self._is_global_system_admin(ctx)

        if workspace_id != ctx.workspace_id and not is_sys_admin:
            self._deny(
                ctx,
                audit_workspace_id=ctx.workspace_id,
                action=action,
                target_type=target_type,
                target_id=target_id or str(workspace_id),
                reason="cross_workspace_access_denied",
                exc=WorkspaceNotFoundError("Workspace not found."),
            )

        stmt = sa.select(Workspace).where(Workspace.id == workspace_id)
        if lock_workspace:
            stmt = stmt.with_for_update()
        workspace = self.db.execute(stmt).scalar_one_or_none()
        if workspace is None:
            raise WorkspaceNotFoundError("Workspace not found.")

        if required_scope.value not in ctx.effective_scopes:
            self._deny(
                ctx,
                audit_workspace_id=workspace.id,
                action=action,
                target_type=target_type,
                target_id=target_id or str(workspace.id),
                reason="missing_required_scope",
                extra_details={"required_scope": required_scope.value},
                exc=TenantPermissionDeniedError(
                    f"Credential lacks required scope '{required_scope.value}'."
                ),
            )

        caller_member = self.db.execute(
            sa.select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace.id,
                WorkspaceMember.user_id == ctx.user_id,
            )
        ).scalar_one_or_none()

        if not is_sys_admin:
            if caller_member is None or not caller_member.is_active:
                self._deny(
                    ctx,
                    audit_workspace_id=workspace.id,
                    action=action,
                    target_type=target_type,
                    target_id=target_id or str(workspace.id),
                    reason="caller_membership_inactive",
                    exc=TenantPermissionDeniedError("Caller workspace membership is inactive or missing."),
                )

        if require_active_workspace and not workspace.is_active:
            raise WorkspaceConflictError("Workspace is inactive.")

        return workspace, caller_member

    # ------------------------------------------------------------------
    # Workspace management
    # ------------------------------------------------------------------

    def create_workspace(self, ctx: SecurityContext, payload: WorkspaceCreateRequest) -> Workspace:
        """Atomically create a new isolated workspace, initial OWNER membership, and audit entry."""
        self._assert_db_principal(ctx, action="workspace.create", target_type="workspace")

        if not ctx.is_superuser or Scope.WORKSPACES_CREATE.value not in ctx.effective_scopes:
            self._deny(
                ctx,
                audit_workspace_id=ctx.workspace_id,
                action="workspace.create",
                target_type="workspace",
                target_id=payload.slug,
                reason="superuser_workspace_create_required",
                extra_details={"slug": payload.slug, "required_scope": Scope.WORKSPACES_CREATE.value},
                exc=TenantPermissionDeniedError(
                    "Only authorized global superusers with 'workspaces:create' scope can create workspaces."
                ),
            )

        existing = self.db.execute(
            sa.select(Workspace).where(Workspace.slug == payload.slug)
        ).scalar_one_or_none()
        if existing is not None:
            raise WorkspaceConflictError(f"Workspace slug '{payload.slug}' is already in use.")

        workspace = Workspace(
            id=uuid.uuid4(),
            name=payload.name,
            slug=payload.slug,
            created_by_user_id=ctx.user_id,
            is_active=True,
        )
        self.db.add(workspace)
        try:
            self.db.flush()
        except IntegrityError as exc:
            self.db.rollback()
            raise WorkspaceConflictError(f"Workspace slug '{payload.slug}' is already in use.") from exc

        owner_member = WorkspaceMember(
            id=uuid.uuid4(),
            workspace_id=workspace.id,
            user_id=ctx.user_id,
            role=WorkspaceRole.OWNER.value,
            is_active=True,
        )
        self.db.add(owner_member)

        record_audit_success(
            self.db,
            workspace_id=workspace.id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action="workspace.create",
            target_type="workspace",
            target_id=workspace.id,
            details={"name": workspace.name, "slug": workspace.slug},
        )
        self.db.commit()
        self.db.refresh(workspace)
        return workspace

    def list_workspaces(
        self,
        ctx: SecurityContext,
        *,
        skip: int = 0,
        limit: int = 50,
    ) -> tuple[list[Workspace], int]:
        """List accessible workspaces (caller's bound workspace, or all for global system:admin)."""
        self._assert_db_principal(ctx, action="workspace.list", target_type="workspace")
        if Scope.WORKSPACE_READ.value not in ctx.effective_scopes:
            self._deny(
                ctx,
                audit_workspace_id=ctx.workspace_id,
                action="workspace.list",
                target_type="workspace",
                target_id=None,
                reason="missing_required_scope",
                extra_details={"required_scope": Scope.WORKSPACE_READ.value},
                exc=TenantPermissionDeniedError("Credential lacks 'workspace:read' scope."),
            )

        base = sa.select(Workspace)
        if not self._is_global_system_admin(ctx):
            base = base.where(Workspace.id == ctx.workspace_id)

        total = int(
            self.db.execute(sa.select(sa.func.count()).select_from(base.subquery())).scalar_one()
        )
        rows = list(
            self.db.execute(
                base.order_by(Workspace.created_at.desc()).offset(skip).limit(limit)
            ).scalars()
        )
        return rows, total

    def get_workspace(self, ctx: SecurityContext, workspace_id: uuid.UUID) -> Workspace:
        """Retrieve a workspace visible to the caller's security context."""
        workspace, _ = self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.WORKSPACE_READ,
            action="workspace.read",
            target_type="workspace",
            target_id=workspace_id,
        )
        return workspace

    def update_workspace(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        payload: WorkspaceUpdateRequest,
    ) -> Workspace:
        """Update workspace name or active status (superuser required for reactivation)."""
        if payload.name is None and payload.is_active is None:
            raise TenantValidationError("At least one field ('name' or 'is_active') must be provided.")

        workspace, caller_member = self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.WORKSPACE_ADMIN,
            action="workspace.update",
            target_type="workspace",
            target_id=workspace_id,
            lock_workspace=True,
        )

        is_sys_admin = self._is_global_system_admin(ctx)
        if not is_sys_admin:
            if caller_member is None or caller_member.role != WorkspaceRole.OWNER.value:
                self._deny(
                    ctx,
                    audit_workspace_id=workspace.id,
                    action="workspace.update",
                    target_type="workspace",
                    target_id=workspace.id,
                    reason="owner_role_required",
                    exc=TenantPermissionDeniedError("Only workspace owners can modify workspace settings."),
                )

        previous_is_active = workspace.is_active
        if payload.is_active is True and not previous_is_active and not is_sys_admin:
            self._deny(
                ctx,
                audit_workspace_id=workspace.id,
                action="workspace.reactivate",
                target_type="workspace",
                target_id=workspace.id,
                reason="superuser_required_for_reactivation",
                exc=TenantPermissionDeniedError("Only global superusers can reactivate an inactive workspace."),
            )

        if payload.name is not None:
            workspace.name = payload.name
        if payload.is_active is not None:
            workspace.is_active = payload.is_active

        cancelled_jobs_count = 0
        if payload.is_active is False and previous_is_active:
            from app.services.ingestion_queue import IngestionJobQueueService

            bind = self.db.get_bind()
            if bind is not None and sa.inspect(bind).has_table("ingestion_jobs"):
                cancelled_jobs_count = IngestionJobQueueService(self.db).cancel_workspace_jobs(
                    workspace.id,
                    error_code="workspace_inactive",
                    commit=False,
                )

        action = "workspace.update"
        if payload.is_active is False and previous_is_active:
            action = "workspace.deactivate"
        elif payload.is_active is True and not previous_is_active:
            action = "workspace.reactivate"

        audit_details: dict[str, object] = {
            "name": workspace.name,
            "is_active": workspace.is_active,
            "previous_is_active": previous_is_active,
        }
        if cancelled_jobs_count:
            audit_details["reason"] = f"cancelled_{cancelled_jobs_count}_active_jobs"

        record_audit_success(
            self.db,
            workspace_id=workspace.id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action=action,
            target_type="workspace",
            target_id=workspace.id,
            details=audit_details,
        )
        self.db.commit()
        self.db.refresh(workspace)
        return workspace

    # ------------------------------------------------------------------
    # Global user provisioning (superuser-only, never promotes superuser)
    # ------------------------------------------------------------------

    def create_user(self, ctx: SecurityContext, payload: AdminUserCreateRequest) -> User:
        """Provision a standard (non-superuser) user identity for subsequent workspace membership."""
        self._assert_db_principal(ctx, action="user.create", target_type="user")
        if not self._is_global_system_admin(ctx):
            self._deny(
                ctx,
                audit_workspace_id=ctx.workspace_id,
                action="user.create",
                target_type="user",
                target_id=None,
                reason="system_admin_required",
                exc=TenantPermissionDeniedError("Only global superusers with 'system:admin' can provision users."),
            )

        if payload.email is not None:
            existing = self.db.execute(
                sa.select(User).where(sa.func.lower(User.email) == payload.email.lower())
            ).scalar_one_or_none()
            if existing is not None:
                raise UserConflictError("A user with this email already exists.")

        user = User(
            id=uuid.uuid4(),
            email=payload.email,
            display_name=payload.display_name,
            is_active=True,
            is_superuser=False,
        )
        self.db.add(user)
        try:
            self.db.flush()
        except IntegrityError as exc:
            self.db.rollback()
            raise UserConflictError("A user with this email already exists.") from exc

        record_audit_success(
            self.db,
            workspace_id=ctx.workspace_id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action="user.create",
            target_type="user",
            target_id=user.id,
            details={"name": user.display_name, "target_user_id": str(user.id)},
        )
        self.db.commit()
        self.db.refresh(user)
        return user

    # ------------------------------------------------------------------
    # Workspace membership management
    # ------------------------------------------------------------------

    def _assert_member_hierarchy(
        self,
        ctx: SecurityContext,
        caller_member: WorkspaceMember | None,
        *,
        workspace_id: uuid.UUID,
        action: str,
        target_user: User,
        existing_member_role: str | None = None,
        new_role: str | None = None,
    ) -> None:
        """Enforce strict role hierarchy and superuser protection on membership operations."""
        if self._is_global_system_admin(ctx):
            return

        if target_user.is_superuser:
            self._deny(
                ctx,
                audit_workspace_id=workspace_id,
                action=action,
                target_type="workspace_member",
                target_id=target_user.id,
                reason="cannot_modify_superuser",
                extra_details={"target_user_id": str(target_user.id)},
                exc=TenantPermissionDeniedError("Workspace roles cannot modify a global superuser."),
            )

        assert caller_member is not None
        caller_rank = ROLE_RANK[caller_member.role]
        if caller_rank < ROLE_RANK[WorkspaceRole.ADMIN.value]:
            self._deny(
                ctx,
                audit_workspace_id=workspace_id,
                action=action,
                target_type="workspace_member",
                target_id=target_user.id,
                reason="insufficient_role_rank",
                exc=TenantPermissionDeniedError("Caller role cannot manage workspace memberships."),
            )

        # Admins (rank 3) can only add/modify/revoke MEMBER (2) and VIEWER (1), never ADMIN (3) or OWNER (4).
        if caller_member.role == WorkspaceRole.ADMIN.value:
            if existing_member_role is not None and ROLE_RANK[existing_member_role] >= caller_rank:
                self._deny(
                    ctx,
                    audit_workspace_id=workspace_id,
                    action=action,
                    target_type="workspace_member",
                    target_id=target_user.id,
                    reason="cannot_modify_higher_or_equal_role",
                    extra_details={"target_user_id": str(target_user.id), "role": existing_member_role},
                    exc=TenantPermissionDeniedError(
                        "Administrators cannot modify owners or other administrators."
                    ),
                )
            if new_role is not None and ROLE_RANK[new_role] >= caller_rank:
                self._deny(
                    ctx,
                    audit_workspace_id=workspace_id,
                    action=action,
                    target_type="workspace_member",
                    target_id=target_user.id,
                    reason="cannot_assign_higher_or_equal_role",
                    extra_details={"target_user_id": str(target_user.id), "new_role": new_role},
                    exc=TenantPermissionDeniedError(
                        "Administrators can only assign 'member' or 'viewer' roles."
                    ),
                )

    def _revoke_user_workspace_keys(self, workspace_id: uuid.UUID, user_id: uuid.UUID) -> int:
        """Revoke all active API keys for a user inside a workspace (prevents silent resurrection)."""
        active_keys = list(
            self.db.execute(
                sa.select(APIKey)
                .where(
                    APIKey.workspace_id == workspace_id,
                    APIKey.user_id == user_id,
                    APIKey.is_active.is_(True),
                )
                .with_for_update()
            ).scalars()
        )
        for key in active_keys:
            key.is_active = False
        return len(active_keys)

    def list_members(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        *,
        skip: int = 0,
        limit: int = 50,
    ) -> tuple[list[WorkspaceMember], int]:
        """List workspace memberships (without exposing user emails across tenant boundaries)."""
        self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.MEMBERS_READ,
            action="member.list",
            target_type="workspace_member",
            target_id=workspace_id,
        )
        base = sa.select(WorkspaceMember).where(WorkspaceMember.workspace_id == workspace_id)
        total = int(
            self.db.execute(sa.select(sa.func.count()).select_from(base.subquery())).scalar_one()
        )
        rows = list(
            self.db.execute(
                base.order_by(WorkspaceMember.created_at.asc()).offset(skip).limit(limit)
            ).scalars()
        )
        return rows, total

    def add_member(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        payload: WorkspaceMemberAddRequest,
    ) -> WorkspaceMember:
        """Add an existing active user to a workspace with explicit role checks."""
        workspace, caller_member = self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.MEMBERS_WRITE,
            action="member.add",
            target_type="workspace_member",
            target_id=payload.user_id,
            lock_workspace=True,
            require_active_workspace=True,
        )

        target_user = self.db.execute(
            sa.select(User).where(User.id == payload.user_id)
        ).scalar_one_or_none()
        if target_user is None:
            raise MemberNotFoundError("Target user not found.")
        if not target_user.is_active:
            raise MemberConflictError("Cannot add an inactive user to a workspace.")

        self._assert_member_hierarchy(
            ctx,
            caller_member,
            workspace_id=workspace.id,
            action="member.add",
            target_user=target_user,
            new_role=payload.role.value,
        )

        existing = self.db.execute(
            sa.select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace.id,
                WorkspaceMember.user_id == target_user.id,
            )
        ).scalar_one_or_none()
        if existing is not None:
            raise MemberConflictError(
                "User already has a membership record in this workspace; use PATCH to modify or reactivate."
            )

        member = WorkspaceMember(
            id=uuid.uuid4(),
            workspace_id=workspace.id,
            user_id=target_user.id,
            role=payload.role.value,
            is_active=True,
        )
        self.db.add(member)
        record_audit_success(
            self.db,
            workspace_id=workspace.id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action="member.add",
            target_type="workspace_member",
            target_id=target_user.id,
            details={"target_user_id": str(target_user.id), "role": member.role},
        )
        self.db.commit()
        self.db.refresh(member)
        return member

    def update_member(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        payload: WorkspaceMemberUpdateRequest,
    ) -> WorkspaceMember:
        """Update role or active status with concurrency-safe last-active-owner protection."""
        if payload.role is None and payload.is_active is None:
            raise TenantValidationError("At least one field ('role' or 'is_active') must be provided.")

        # Serializes concurrent owner demotions/revocations on the parent Workspace row.
        workspace, caller_member = self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.MEMBERS_WRITE,
            action="member.update",
            target_type="workspace_member",
            target_id=user_id,
            lock_workspace=True,
            require_active_workspace=True,
        )

        member = self.db.execute(
            sa.select(WorkspaceMember)
            .where(
                WorkspaceMember.workspace_id == workspace.id,
                WorkspaceMember.user_id == user_id,
            )
            .with_for_update()
        ).scalar_one_or_none()
        if member is None:
            raise MemberNotFoundError("Workspace membership not found.")

        target_user = self.db.execute(sa.select(User).where(User.id == user_id)).scalar_one()
        self._assert_member_hierarchy(
            ctx,
            caller_member,
            workspace_id=workspace.id,
            action="member.update",
            target_user=target_user,
            existing_member_role=member.role,
            new_role=payload.role.value if payload.role is not None else None,
        )

        if payload.is_active is True and not target_user.is_active:
            raise MemberConflictError("Cannot reactivate membership for an inactive user account.")

        previous_role = member.role
        previous_is_active = member.is_active
        resulting_role = payload.role.value if payload.role is not None else member.role
        resulting_active = payload.is_active if payload.is_active is not None else member.is_active

        # Last-active-owner invariant
        loses_active_owner = (
            previous_role == WorkspaceRole.OWNER.value
            and previous_is_active
            and (resulting_role != WorkspaceRole.OWNER.value or not resulting_active)
        )
        if loses_active_owner:
            active_owners = list(
                self.db.execute(
                    sa.select(WorkspaceMember.id)
                    .where(
                        WorkspaceMember.workspace_id == workspace.id,
                        WorkspaceMember.role == WorkspaceRole.OWNER.value,
                        WorkspaceMember.is_active.is_(True),
                    )
                    .with_for_update()
                ).scalars()
            )
            if len(active_owners) <= 1:
                self._deny(
                    ctx,
                    audit_workspace_id=workspace.id,
                    action="member.update",
                    target_type="workspace_member",
                    target_id=user_id,
                    reason="last_active_owner",
                    extra_details={"target_user_id": str(user_id)},
                    exc=MemberConflictError(
                        "Cannot demote or deactivate the last active owner of the workspace."
                    ),
                )

        member.role = resulting_role
        member.is_active = resulting_active

        revoked_keys_count = 0
        if not resulting_active and previous_is_active:
            revoked_keys_count = self._revoke_user_workspace_keys(workspace.id, user_id)

        action = "member.update"
        if not resulting_active and previous_is_active:
            action = "member.revoke"
        elif resulting_active and not previous_is_active:
            action = "member.reactivate"

        record_audit_success(
            self.db,
            workspace_id=workspace.id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action=action,
            target_type="workspace_member",
            target_id=user_id,
            details={
                "target_user_id": str(user_id),
                "previous_role": previous_role,
                "new_role": resulting_role,
                "previous_is_active": previous_is_active,
                "is_active": resulting_active,
                "revoked_keys_count": revoked_keys_count,
            },
        )
        self.db.commit()
        self.db.refresh(member)
        return member

    def revoke_member(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> WorkspaceMember:
        """Soft-revoke a workspace member and immediately revoke all their workspace API keys."""
        workspace, caller_member = self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.MEMBERS_WRITE,
            action="member.revoke",
            target_type="workspace_member",
            target_id=user_id,
            lock_workspace=True,
            require_active_workspace=True,
        )

        member = self.db.execute(
            sa.select(WorkspaceMember)
            .where(
                WorkspaceMember.workspace_id == workspace.id,
                WorkspaceMember.user_id == user_id,
            )
            .with_for_update()
        ).scalar_one_or_none()
        if member is None:
            raise MemberNotFoundError("Workspace membership not found.")

        target_user = self.db.execute(sa.select(User).where(User.id == user_id)).scalar_one()
        self._assert_member_hierarchy(
            ctx,
            caller_member,
            workspace_id=workspace.id,
            action="member.revoke",
            target_user=target_user,
            existing_member_role=member.role,
        )

        if not member.is_active:
            raise MemberConflictError("Workspace membership is already revoked.")

        if member.role == WorkspaceRole.OWNER.value:
            active_owners = list(
                self.db.execute(
                    sa.select(WorkspaceMember.id)
                    .where(
                        WorkspaceMember.workspace_id == workspace.id,
                        WorkspaceMember.role == WorkspaceRole.OWNER.value,
                        WorkspaceMember.is_active.is_(True),
                    )
                    .with_for_update()
                ).scalars()
            )
            if len(active_owners) <= 1:
                self._deny(
                    ctx,
                    audit_workspace_id=workspace.id,
                    action="member.revoke",
                    target_type="workspace_member",
                    target_id=user_id,
                    reason="last_active_owner",
                    extra_details={"target_user_id": str(user_id)},
                    exc=MemberConflictError("Cannot revoke the last active owner of the workspace."),
                )

        member.is_active = False
        revoked_keys_count = self._revoke_user_workspace_keys(workspace.id, user_id)

        record_audit_success(
            self.db,
            workspace_id=workspace.id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action="member.revoke",
            target_type="workspace_member",
            target_id=user_id,
            details={
                "target_user_id": str(user_id),
                "role": member.role,
                "is_active": False,
                "revoked_keys_count": revoked_keys_count,
            },
        )
        self.db.commit()
        self.db.refresh(member)
        return member

    # ------------------------------------------------------------------
    # API-key lifecycle management
    # ------------------------------------------------------------------

    def _assert_key_management_authority(
        self,
        ctx: SecurityContext,
        caller_member: WorkspaceMember | None,
        *,
        workspace_id: uuid.UUID,
        action: str,
        target_id: str | uuid.UUID,
        target_member: WorkspaceMember,
        target_user: User,
    ) -> None:
        """Prevent admins from managing owner/peer-admin keys and protect superusers."""
        if self._is_global_system_admin(ctx):
            return

        if target_user.is_superuser:
            self._deny(
                ctx,
                audit_workspace_id=workspace_id,
                action=action,
                target_type="api_key",
                target_id=target_id,
                reason="cannot_manage_superuser_key",
                extra_details={"target_user_id": str(target_user.id)},
                exc=TenantPermissionDeniedError("Non-superusers cannot manage a superuser's API keys."),
            )

        if target_user.id == ctx.user_id:
            return

        assert caller_member is not None
        caller_rank = ROLE_RANK[caller_member.role]
        target_rank = ROLE_RANK[target_member.role]
        if caller_member.role == WorkspaceRole.ADMIN.value and target_rank >= caller_rank:
            self._deny(
                ctx,
                audit_workspace_id=workspace_id,
                action=action,
                target_type="api_key",
                target_id=target_id,
                reason="cannot_manage_higher_or_equal_role_key",
                extra_details={"target_user_id": str(target_user.id), "role": target_member.role},
                exc=TenantPermissionDeniedError(
                    "Administrators cannot issue, revoke, or rotate keys for owners or other administrators."
                ),
            )

    def _validate_expiration_policy(self, expires_at: datetime | None, *, now: datetime) -> datetime | None:
        if expires_at is None:
            return None
        utc_exp = _ensure_utc(expires_at)
        if utc_exp <= now:
            raise TenantValidationError("API key expiration timestamp must be in the future.")
        max_exp = now + timedelta(days=self.settings.MAX_API_KEY_TTL_DAYS)
        if utc_exp > max_exp:
            raise TenantValidationError(
                f"API key expiration exceeds maximum configured TTL of {self.settings.MAX_API_KEY_TTL_DAYS} days."
            )
        return utc_exp

    def create_api_key(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        payload: APIKeyCreateRequest,
    ) -> APIKeyCreateResponse:
        """Issue a workspace-scoped API key with strict scope-ceiling and delegation checks."""
        workspace, caller_member = self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.API_KEYS_WRITE,
            action="api_key.create",
            target_type="api_key",
            target_id=workspace_id,
            require_active_workspace=True,
        )

        target_user_id = payload.user_id or ctx.user_id
        assert target_user_id is not None

        target_user = self.db.execute(sa.select(User).where(User.id == target_user_id)).scalar_one_or_none()
        if target_user is None or not target_user.is_active:
            raise MemberNotFoundError("Target user not found or inactive.")

        target_member = self.db.execute(
            sa.select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace.id,
                WorkspaceMember.user_id == target_user_id,
                WorkspaceMember.is_active.is_(True),
            )
        ).scalar_one_or_none()
        if target_member is None:
            raise MemberNotFoundError("Target user is not an active member of this workspace.")

        self._assert_key_management_authority(
            ctx,
            caller_member,
            workspace_id=workspace.id,
            action="api_key.create",
            target_id=target_user_id,
            target_member=target_member,
            target_user=target_user,
        )

        # Normalize & validate requested scopes
        cleaned_scopes: list[str] = []
        seen: set[str] = set()
        for raw_scope in payload.scopes:
            s = raw_scope.strip()
            if s not in VALID_SCOPE_VALUES:
                raise TenantValidationError(f"Unknown scope '{raw_scope}'.")
            if s not in seen:
                seen.add(s)
                cleaned_scopes.append(s)
        if not cleaned_scopes:
            raise TenantValidationError("At least one valid scope must be requested.")

        caller_scopes = set(ctx.effective_scopes)
        target_ceiling = get_role_ceiling(target_member.role, is_superuser=target_user.is_superuser)
        disallowed_by_caller = [s for s in cleaned_scopes if s not in caller_scopes]
        disallowed_by_target = [s for s in cleaned_scopes if s not in target_ceiling]
        if disallowed_by_caller or disallowed_by_target:
            self._deny(
                ctx,
                audit_workspace_id=workspace.id,
                action="api_key.create",
                target_type="api_key",
                target_id=target_user_id,
                reason="scope_escalation_denied",
                extra_details={
                    "target_user_id": str(target_user_id),
                    "requested_scopes": cleaned_scopes,
                },
                exc=TenantPermissionDeniedError(
                    "Requested scopes exceed caller effective scopes or target role permissions."
                ),
            )

        now = _utcnow()
        normalized_exp = self._validate_expiration_policy(payload.expires_at, now=now)

        raw_key, key_prefix, hashed_secret = generate_api_key(env=self.settings.APP_ENV, name=payload.name)
        key_obj = APIKey(
            id=uuid.uuid4(),
            user_id=target_user.id,
            workspace_id=workspace.id,
            key_prefix=key_prefix,
            hashed_secret=hashed_secret,
            name=payload.name,
            scopes=cleaned_scopes,
            is_active=True,
            expires_at=normalized_exp,
        )
        self.db.add(key_obj)
        self.db.flush()

        record_audit_success(
            self.db,
            workspace_id=workspace.id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action="api_key.create",
            target_type="api_key",
            target_id=key_obj.id,
            details={
                "name": key_obj.name,
                "key_prefix": key_obj.key_prefix,
                "scopes": key_obj.scopes,
                "target_user_id": str(target_user.id),
                "expires_at": normalized_exp.isoformat() if normalized_exp else None,
            },
        )
        self.db.commit()
        self.db.refresh(key_obj)

        return APIKeyCreateResponse(
            id=key_obj.id,
            key=raw_key,
            key_prefix=key_obj.key_prefix,
            name=key_obj.name,
            user_id=key_obj.user_id,
            workspace_id=key_obj.workspace_id,
            scopes=list(key_obj.scopes),
            created_at=key_obj.created_at,
            expires_at=key_obj.expires_at,
        )

    def list_api_keys(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        *,
        user_id: uuid.UUID | None = None,
        skip: int = 0,
        limit: int = 50,
    ) -> tuple[list[APIKey], int]:
        """List non-secret API key metadata strictly within the target workspace."""
        self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.API_KEYS_READ,
            action="api_key.list",
            target_type="api_key",
            target_id=workspace_id,
        )
        base = sa.select(APIKey).where(APIKey.workspace_id == workspace_id)
        if user_id is not None:
            base = base.where(APIKey.user_id == user_id)

        total = int(
            self.db.execute(sa.select(sa.func.count()).select_from(base.subquery())).scalar_one()
        )
        rows = list(
            self.db.execute(
                base.order_by(APIKey.created_at.desc()).offset(skip).limit(limit)
            ).scalars()
        )
        return rows, total

    def revoke_api_key(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        key_id: uuid.UUID,
    ) -> APIKey:
        """Revoke an active API key inside a workspace."""
        workspace, caller_member = self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.API_KEYS_WRITE,
            action="api_key.revoke",
            target_type="api_key",
            target_id=key_id,
        )

        key_obj = self.db.execute(
            sa.select(APIKey)
            .where(APIKey.id == key_id, APIKey.workspace_id == workspace.id)
            .with_for_update()
        ).scalar_one_or_none()
        if key_obj is None:
            raise APIKeyNotFoundError("API key not found.")

        target_user = self.db.execute(sa.select(User).where(User.id == key_obj.user_id)).scalar_one()
        target_member = self.db.execute(
            sa.select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace.id,
                WorkspaceMember.user_id == key_obj.user_id,
            )
        ).scalar_one()

        self._assert_key_management_authority(
            ctx,
            caller_member,
            workspace_id=workspace.id,
            action="api_key.revoke",
            target_id=key_id,
            target_member=target_member,
            target_user=target_user,
        )

        if not key_obj.is_active:
            raise APIKeyConflictError("API key is already revoked.")

        key_obj.is_active = False
        record_audit_success(
            self.db,
            workspace_id=workspace.id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action="api_key.revoke",
            target_type="api_key",
            target_id=key_obj.id,
            details={
                "name": key_obj.name,
                "key_prefix": key_obj.key_prefix,
                "target_user_id": str(key_obj.user_id),
            },
        )
        self.db.commit()
        self.db.refresh(key_obj)
        return key_obj

    def rotate_api_key(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        key_id: uuid.UUID,
        payload: APIKeyRotateRequest,
    ) -> APIKeyCreateResponse:
        """Atomically rotate an active, unexpired, unrotated API key with FOR UPDATE single-successor protection."""
        workspace, caller_member = self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.API_KEYS_WRITE,
            action="api_key.rotate",
            target_type="api_key",
            target_id=key_id,
            require_active_workspace=True,
        )

        if payload.grace_period_seconds > self.settings.MAX_ROTATION_GRACE_SECONDS:
            raise TenantValidationError(
                f"Rotation grace period cannot exceed {self.settings.MAX_ROTATION_GRACE_SECONDS} seconds."
            )

        old_key = self.db.execute(
            sa.select(APIKey)
            .where(APIKey.id == key_id, APIKey.workspace_id == workspace.id)
            .with_for_update()
        ).scalar_one_or_none()
        if old_key is None:
            raise APIKeyNotFoundError("API key not found.")

        target_user = self.db.execute(sa.select(User).where(User.id == old_key.user_id)).scalar_one()
        target_member = self.db.execute(
            sa.select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace.id,
                WorkspaceMember.user_id == old_key.user_id,
            )
        ).scalar_one_or_none()
        if target_member is None or not target_member.is_active or not target_user.is_active:
            self._deny(
                ctx,
                audit_workspace_id=workspace.id,
                action="api_key.rotate",
                target_type="api_key",
                target_id=old_key.id,
                reason="target_membership_inactive",
                exc=APIKeyConflictError("Cannot rotate an API key for an inactive member or user."),
            )
        assert target_member is not None

        self._assert_key_management_authority(
            ctx,
            caller_member,
            workspace_id=workspace.id,
            action="api_key.rotate",
            target_id=old_key.id,
            target_member=target_member,
            target_user=target_user,
        )

        if not old_key.is_active:
            self._deny(
                ctx,
                audit_workspace_id=workspace.id,
                action="api_key.rotate",
                target_type="api_key",
                target_id=old_key.id,
                reason="rotate_revoked_key_denied",
                exc=APIKeyConflictError("Cannot rotate a revoked API key."),
            )

        if old_key.replaced_by_key_id is not None:
            self._deny(
                ctx,
                audit_workspace_id=workspace.id,
                action="api_key.rotate",
                target_type="api_key",
                target_id=old_key.id,
                reason="rotate_already_rotated_key_denied",
                exc=APIKeyConflictError("API key has already been rotated."),
            )

        now = _utcnow()
        old_expires_at: datetime | None = old_key.expires_at
        if old_expires_at is not None:
            if old_expires_at.tzinfo is None:
                old_expires_at = old_expires_at.replace(tzinfo=timezone.utc)
            if old_expires_at <= now:
                self._deny(
                    ctx,
                    audit_workspace_id=workspace.id,
                    action="api_key.rotate",
                    target_type="api_key",
                    target_id=old_key.id,
                    reason="rotate_expired_key_denied",
                    exc=APIKeyConflictError("Cannot rotate an expired API key."),
                )

        # Compute non-escalated successor scopes (clamped by current target role and caller scopes)
        candidate_scopes = get_effective_scopes(
            target_member.role,
            list(old_key.scopes),
            is_superuser=target_user.is_superuser,
        )
        disallowed = [s for s in candidate_scopes if s not in ctx.effective_scopes]
        if disallowed or not candidate_scopes:
            self._deny(
                ctx,
                audit_workspace_id=workspace.id,
                action="api_key.rotate",
                target_type="api_key",
                target_id=old_key.id,
                reason="rotation_scope_escalation_denied",
                extra_details={"requested_scopes": list(old_key.scopes)},
                exc=TenantPermissionDeniedError(
                    "Caller lacks scopes required to rotate this API key without privilege loss/escalation."
                ),
            )

        # Expiration policy: never extend expiration past old_key.expires_at or max TTL
        requested_exp = self._validate_expiration_policy(payload.expires_at, now=now)
        if old_expires_at is not None:
            if requested_exp is None:
                new_expires_at: datetime | None = old_expires_at
            elif requested_exp > old_expires_at:
                raise TenantValidationError(
                    "Rotated API key expiration cannot exceed the prior key's expiration timestamp."
                )
            else:
                new_expires_at = requested_exp
        else:
            new_expires_at = requested_exp

        new_name = (payload.name or old_key.name).strip()[:100]
        raw_key, key_prefix, hashed_secret = generate_api_key(env=self.settings.APP_ENV, name=new_name)
        new_key = APIKey(
            id=uuid.uuid4(),
            user_id=old_key.user_id,
            workspace_id=workspace.id,
            key_prefix=key_prefix,
            hashed_secret=hashed_secret,
            name=new_name,
            scopes=candidate_scopes,
            is_active=True,
            expires_at=new_expires_at,
        )
        self.db.add(new_key)
        self.db.flush()

        old_key.replaced_by_key_id = new_key.id
        if payload.grace_period_seconds == 0:
            old_key.is_active = False
        else:
            grace_cutoff = now + timedelta(seconds=payload.grace_period_seconds)
            if old_expires_at is not None and old_expires_at < grace_cutoff:
                old_key.expires_at = old_expires_at
            else:
                old_key.expires_at = grace_cutoff

        record_audit_success(
            self.db,
            workspace_id=workspace.id,
            actor_user_id=ctx.user_id,
            actor_api_key_id=ctx.api_key_id,
            action="api_key.rotate",
            target_type="api_key",
            target_id=old_key.id,
            details={
                "name": new_key.name,
                "key_prefix": new_key.key_prefix,
                "replaced_key_id": str(old_key.id),
                "successor_key_id": str(new_key.id),
                "grace_period_seconds": payload.grace_period_seconds,
                "scopes": candidate_scopes,
                "target_user_id": str(old_key.user_id),
                "expires_at": new_expires_at.isoformat() if new_expires_at else None,
            },
        )
        self.db.commit()
        self.db.refresh(new_key)

        return APIKeyCreateResponse(
            id=new_key.id,
            key=raw_key,
            key_prefix=new_key.key_prefix,
            name=new_key.name,
            user_id=new_key.user_id,
            workspace_id=new_key.workspace_id,
            scopes=list(new_key.scopes),
            created_at=new_key.created_at,
            expires_at=new_key.expires_at,
        )

    # ------------------------------------------------------------------
    # Audit logs (read-only, strictly workspace-scoped)
    # ------------------------------------------------------------------

    def list_audit_logs(
        self,
        ctx: SecurityContext,
        workspace_id: uuid.UUID,
        *,
        action: str | None = None,
        outcome: str | None = None,
        skip: int = 0,
        limit: int = 50,
    ) -> tuple[list[AuditLog], int]:
        """Query append-only administrative audit logs strictly scoped to a single workspace."""
        self._require_workspace_and_scope(
            ctx,
            workspace_id,
            required_scope=Scope.AUDIT_READ,
            action="audit_log.list",
            target_type="audit_log",
            target_id=workspace_id,
        )
        base = sa.select(AuditLog).where(AuditLog.workspace_id == workspace_id)
        if action:
            base = base.where(AuditLog.action == action.strip())
        if outcome:
            if outcome not in ("success", "denied"):
                raise TenantValidationError("Outcome filter must be 'success' or 'denied'.")
            base = base.where(AuditLog.outcome == outcome)

        total = int(
            self.db.execute(sa.select(sa.func.count()).select_from(base.subquery())).scalar_one()
        )
        rows = list(
            self.db.execute(
                base.order_by(AuditLog.created_at.desc()).offset(skip).limit(limit)
            ).scalars()
        )
        return rows, total
