"""Role definitions, capability permissions, and scope intersection for tenant authorization."""

from enum import Enum


class WorkspaceRole(str, Enum):
    """Hierarchical workspace membership roles."""

    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"


class Scope(str, Enum):
    """Fine-grained permission scopes for API keys and operations."""

    DOCUMENTS_READ = "documents:read"
    DOCUMENTS_WRITE = "documents:write"
    DOCUMENTS_DELETE = "documents:delete"
    QA_ANSWER = "qa:answer"
    EVALUATION_READ = "evaluation:read"
    EVALUATION_WRITE = "evaluation:write"
    WORKSPACE_ADMIN = "workspace:admin"


# Role-to-permitted-scopes mapping (ceiling matrix)
ROLE_PERMISSIONS: dict[str, set[str]] = {
    WorkspaceRole.OWNER.value: {
        Scope.DOCUMENTS_READ.value,
        Scope.DOCUMENTS_WRITE.value,
        Scope.DOCUMENTS_DELETE.value,
        Scope.QA_ANSWER.value,
        Scope.EVALUATION_READ.value,
        Scope.EVALUATION_WRITE.value,
        Scope.WORKSPACE_ADMIN.value,
    },
    WorkspaceRole.ADMIN.value: {
        Scope.DOCUMENTS_READ.value,
        Scope.DOCUMENTS_WRITE.value,
        Scope.DOCUMENTS_DELETE.value,
        Scope.QA_ANSWER.value,
        Scope.EVALUATION_READ.value,
        Scope.EVALUATION_WRITE.value,
    },
    WorkspaceRole.MEMBER.value: {
        Scope.DOCUMENTS_READ.value,
        Scope.DOCUMENTS_WRITE.value,
        Scope.DOCUMENTS_DELETE.value,  # restricted to owned documents by deletion policy
        Scope.QA_ANSWER.value,
        Scope.EVALUATION_READ.value,
    },
    WorkspaceRole.VIEWER.value: {
        Scope.DOCUMENTS_READ.value,
        Scope.QA_ANSWER.value,
        Scope.EVALUATION_READ.value,
    },
}


def get_effective_scopes(role: str, key_scopes: list[str]) -> list[str]:
    """Compute effective scopes via the intersection of API key scopes and role permissions.

    effective_scopes = key.scopes ∩ role_permissions(membership.role)
    """
    allowed_by_role = ROLE_PERMISSIONS.get(role, set())
    effective = set(key_scopes) & allowed_by_role
    return sorted(effective)

