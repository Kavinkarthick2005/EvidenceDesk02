"""Authentication and tenant security foundations."""

from app.auth.crypto import generate_api_key, hash_secret, parse_raw_api_key, verify_secret
from app.auth.permissions import ROLE_PERMISSIONS, Scope, WorkspaceRole, get_effective_scopes
from app.auth.schemas import APIKeyCreateRequest, APIKeyCreateResponse, SecurityContext
from app.auth.service import AuthenticationError, authenticate_api_key

__all__ = [
    "APIKeyCreateRequest",
    "APIKeyCreateResponse",
    "AuthenticationError",
    "ROLE_PERMISSIONS",
    "Scope",
    "SecurityContext",
    "WorkspaceRole",
    "authenticate_api_key",
    "generate_api_key",
    "get_effective_scopes",
    "hash_secret",
    "parse_raw_api_key",
    "verify_secret",
]

