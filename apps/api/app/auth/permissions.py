"""Role definitions, capability permissions, and scope intersection for tenant authorization."""

from enum import Enum


class WorkspaceRole(str, Enum):
    """Hierarchical workspace membership roles."""

    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"


ROLE_RANK: dict[str, int] = {
    WorkspaceRole.VIEWER.value: 1,
    WorkspaceRole.MEMBER.value: 2,
    WorkspaceRole.ADMIN.value: 3,
    WorkspaceRole.OWNER.value: 4,
}


class Scope(str, Enum):
    """Fine-grained permission scopes for API keys and operations."""

    DOCUMENTS_READ = "documents:read"
    DOCUMENTS_WRITE = "documents:write"
    DOCUMENTS_DELETE = "documents:delete"
    QA_ANSWER = "qa:answer"
    EVALUATION_READ = "evaluation:read"
    EVALUATION_WRITE = "evaluation:write"
    WORKSPACE_READ = "workspace:read"
    WORKSPACE_ADMIN = "workspace:admin"
    WORKSPACES_CREATE = "workspaces:create"
    MEMBERS_READ = "members:read"
    MEMBERS_WRITE = "members:write"
    API_KEYS_READ = "api_keys:read"
    API_KEYS_WRITE = "api_keys:write"
    AUDIT_READ = "audit:read"
    SYSTEM_ADMIN = "system:admin"


# Scopes strictly reserved for explicit global system superuser keys
GLOBAL_SUPERUSER_SCOPES: frozenset[str] = frozenset({
    Scope.WORKSPACES_CREATE.value,
    Scope.SYSTEM_ADMIN.value,
})


# Role-to-permitted-scopes mapping (workspace ceiling matrix; never grants global superuser scopes)
ROLE_PERMISSIONS: dict[str, set[str]] = {
    WorkspaceRole.OWNER.value: {
        Scope.DOCUMENTS_READ.value,
        Scope.DOCUMENTS_WRITE.value,
        Scope.DOCUMENTS_DELETE.value,
        Scope.QA_ANSWER.value,
        Scope.EVALUATION_READ.value,
        Scope.EVALUATION_WRITE.value,
        Scope.WORKSPACE_READ.value,
        Scope.WORKSPACE_ADMIN.value,
        Scope.MEMBERS_READ.value,
        Scope.MEMBERS_WRITE.value,
        Scope.API_KEYS_READ.value,
        Scope.API_KEYS_WRITE.value,
        Scope.AUDIT_READ.value,
    },
    WorkspaceRole.ADMIN.value: {
        Scope.DOCUMENTS_READ.value,
        Scope.DOCUMENTS_WRITE.value,
        Scope.DOCUMENTS_DELETE.value,
        Scope.QA_ANSWER.value,
        Scope.EVALUATION_READ.value,
        Scope.EVALUATION_WRITE.value,
        Scope.WORKSPACE_READ.value,
        Scope.MEMBERS_READ.value,
        Scope.MEMBERS_WRITE.value,
        Scope.API_KEYS_READ.value,
        Scope.API_KEYS_WRITE.value,
        Scope.AUDIT_READ.value,
    },
    WorkspaceRole.MEMBER.value: {
        Scope.DOCUMENTS_READ.value,
        Scope.DOCUMENTS_WRITE.value,
        Scope.DOCUMENTS_DELETE.value,  # restricted to owned documents by deletion policy
        Scope.QA_ANSWER.value,
        Scope.EVALUATION_READ.value,
        Scope.WORKSPACE_READ.value,
    },
    WorkspaceRole.VIEWER.value: {
        Scope.DOCUMENTS_READ.value,
        Scope.QA_ANSWER.value,
        Scope.EVALUATION_READ.value,
        Scope.WORKSPACE_READ.value,
    },
}


def get_role_ceiling(role: str, is_superuser: bool = False) -> set[str]:
    """Return the maximum permitted scope set for a workspace role (plus explicit superuser scopes if applicable)."""
    allowed = set(ROLE_PERMISSIONS.get(role, set()))
    if is_superuser:
        allowed |= set(GLOBAL_SUPERUSER_SCOPES)
    return allowed


def get_effective_scopes(role: str, key_scopes: list[str], is_superuser: bool = False) -> list[str]:
    """Compute effective scopes via the intersection of API key scopes and role permissions.

    effective_scopes = key.scopes ∩ role_permissions(membership.role[, is_superuser])
    """
    allowed_by_role = get_role_ceiling(role, is_superuser=is_superuser)
    effective = set(key_scopes) & allowed_by_role
    return sorted(effective)

