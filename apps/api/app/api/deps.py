"""FastAPI route dependencies."""

from collections.abc import Generator
import hmac
import logging
import uuid

from fastapi import Depends, Header, HTTPException, Request, status
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.auth.permissions import Scope, WorkspaceRole
from app.auth.schemas import SecurityContext
from app.auth.service import AuthenticationError, authenticate_api_key
from app.core.config import Settings, get_settings
from app.core.metrics import metrics_registry
from app.core.resource_protection import BoundedTokenBucketLimiter
from app.db.session import get_db
from app.generation import get_generation_provider
from app.models.user import DEFAULT_SYSTEM_USER_ID
from app.models.workspace import DEFAULT_WORKSPACE_ID
from app.reranking import RerankerProvider, get_reranker_provider
from app.services.document import DocumentService
from app.services.evaluation import EvaluationService
from app.services.lexical import LexicalRetrievalService
from app.services.qa import QuestionAnsweringService
from app.services.retrieval import RetrievalService
from app.services.tenant import TenantManagementService

logger = logging.getLogger(__name__)


def extract_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> str | None:
    """Extract API credentials from X-API-Key header or Authorization Bearer token."""
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization and authorization.strip():
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() in ("bearer", "apikey"):
            return parts[1].strip()
    return None


def get_db_session(
    settings: Settings = Depends(get_settings),
) -> Generator[Session, None, None]:
    """FastAPI dependency yielding an isolated database session with resolved settings."""
    yield from get_db(settings=settings)


def _enforce_authenticated_rate_limit(
    request: Request,
    ctx: SecurityContext,
    settings: Settings,
) -> SecurityContext:
    """Enforce atomic per-key and per-workspace aggregate rate limits after authentication."""
    if not getattr(settings, "RATE_LIMIT_ENABLED", True):
        return ctx

    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        limiter = BoundedTokenBucketLimiter(max_buckets=settings.RATE_LIMIT_MAX_BUCKETS)
        request.app.state.rate_limiter = limiter

    method = (request.method or "GET").upper()
    path = request.url.path
    if method == "POST" and path == "/qa/answer":
        tier, rpm = "qa", int(settings.RATE_LIMIT_QA_RPM)
    elif method == "POST" and path == "/documents":
        tier, rpm = "upload", int(settings.RATE_LIMIT_UPLOAD_RPM)
    elif path.startswith("/workspaces") or path.startswith("/admin"):
        tier, rpm = "admin", int(settings.RATE_LIMIT_ADMIN_RPM)
    else:
        tier, rpm = "api", int(settings.RATE_LIMIT_API_RPM)

    ws_rpm = max(rpm, int(rpm * float(settings.RATE_LIMIT_WORKSPACE_MULTIPLIER)))
    key_ident = f"key:{ctx.api_key_id}" if getattr(ctx, "api_key_id", None) else f"user:{ctx.user_id}"
    ws_ident = f"ws:{ctx.workspace_id}:{tier}"

    allowed, retry_after = limiter.consume_many(
        [(f"{key_ident}:{tier}", rpm), (ws_ident, ws_rpm)],
        tier=tier,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for '{tier}' operations. Retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )
    return ctx


def get_security_context(
    request: Request,
    api_key: str | None = Depends(extract_api_key),
    x_workspace_id: str | None = Header(default=None, alias="X-Workspace-Id"),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db_session),
) -> SecurityContext:
    """Validate incoming credentials and assemble authoritative SecurityContext.

    Supports:
    - Development mode bypass when auth_is_active is False.
    - Static ADMIN_API_KEY granting full superuser/administrative authority.
    - Static API_KEY granting standard client workspace capabilities.
    - Database-backed dynamic API keys with constant-time hash verification,
      membership check, revocation check, and scope ceiling intersection.
    - Rejection of unauthorized cross-workspace header spoofing.
    """
    if not settings.auth_is_active:
        ctx = SecurityContext(
            user_id=DEFAULT_SYSTEM_USER_ID,
            workspace_id=DEFAULT_WORKSPACE_ID,
            role=WorkspaceRole.OWNER.value,
            effective_scopes=[s.value for s in Scope],
            is_superuser=True,
            is_legacy_static=False,
        )
        return _enforce_authenticated_rate_limit(
            request,
            _apply_workspace_header_override(ctx, x_workspace_id),
            settings,
        )

    if not api_key:
        if settings.METRICS_ENABLED:
            metrics_registry.auth_failures_total.inc(reason="missing_credentials")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Legacy static credentials (disabled in production by default and when AUTH_MODE='database')
    if settings.legacy_static_auth_enabled:
        if settings.ADMIN_API_KEY and hmac.compare_digest(api_key, settings.ADMIN_API_KEY):
            ctx = SecurityContext(
                user_id=DEFAULT_SYSTEM_USER_ID,
                workspace_id=DEFAULT_WORKSPACE_ID,
                role=WorkspaceRole.OWNER.value,
                effective_scopes=[
                    Scope.DOCUMENTS_READ.value,
                    Scope.DOCUMENTS_WRITE.value,
                    Scope.DOCUMENTS_DELETE.value,
                    Scope.QA_ANSWER.value,
                    Scope.EVALUATION_READ.value,
                    Scope.EVALUATION_WRITE.value,
                    Scope.WORKSPACE_ADMIN.value,
                ],
                is_superuser=True,
                is_legacy_static=True,
            )
            return _enforce_authenticated_rate_limit(
            request,
            _apply_workspace_header_override(ctx, x_workspace_id),
            settings,
        )

        if settings.API_KEY and hmac.compare_digest(api_key, settings.API_KEY):
            ctx = SecurityContext(
                user_id=DEFAULT_SYSTEM_USER_ID,
                workspace_id=DEFAULT_WORKSPACE_ID,
                role=WorkspaceRole.OWNER.value,
                effective_scopes=[
                    Scope.DOCUMENTS_READ.value,
                    Scope.DOCUMENTS_WRITE.value,
                    Scope.DOCUMENTS_DELETE.value,
                    Scope.QA_ANSWER.value,
                ],
                is_superuser=False,
                is_legacy_static=True,
            )
            return _enforce_authenticated_rate_limit(
            request,
            _apply_workspace_header_override(ctx, x_workspace_id),
            settings,
        )

    # Dynamic database-backed API key check
    try:
        ctx = authenticate_api_key(db, api_key)
    except AuthenticationError:
        if settings.METRICS_ENABLED:
            metrics_registry.auth_failures_total.inc(reason="invalid_credentials")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    except Exception as exc:
        logger.error("Authentication error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials.",
            headers={"WWW-Authenticate": "ApiKey"},
        ) from exc

    return _apply_workspace_header_override(ctx, x_workspace_id)


def _apply_workspace_header_override(
    ctx: SecurityContext,
    x_workspace_id: str | None,
) -> SecurityContext:
    """Validate optional X-Workspace-Id header and fail closed on any cross-workspace pivot."""
    if not x_workspace_id or not x_workspace_id.strip():
        return ctx

    try:
        target_ws_id = uuid.UUID(x_workspace_id.strip())
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid X-Workspace-Id format: '{x_workspace_id}'.",
        )

    if target_ws_id == ctx.workspace_id:
        return ctx

    if ctx.is_legacy_static:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Legacy static credentials are strictly restricted to their bound default workspace.",
        )

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Forbidden: Cross-workspace X-Workspace-Id override is not permitted.",
    )


def require_api_key(
    ctx: SecurityContext = Depends(get_security_context),
) -> SecurityContext:
    """Validate client or administrative credentials and return verified SecurityContext."""
    return ctx


def require_db_credential(
    ctx: SecurityContext = Depends(get_security_context),
) -> SecurityContext:
    """Reject legacy static API keys on tenant-management and audit endpoints."""
    if ctx.is_legacy_static:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Legacy static credentials cannot access tenant management endpoints.",
        )
    return ctx


def require_admin_key(
    ctx: SecurityContext = Depends(get_security_context),
) -> SecurityContext:
    """Validate administrative credentials for sensitive operations (e.g. evaluation runs).

    Rejects standard client API keys without administrative privileges with HTTP 403 Forbidden.
    """
    if (
        ctx.has_scope(Scope.SYSTEM_ADMIN.value)
        or ctx.has_scope(Scope.WORKSPACE_ADMIN.value)
        or ctx.has_scope(Scope.EVALUATION_WRITE.value)
    ):
        return ctx

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Administrative privileges required.",
    )


def require_scope(required_scope: Scope | str):
    """Factory creating a FastAPI dependency enforcing a specific permission scope."""
    scope_val = required_scope.value if isinstance(required_scope, Scope) else str(required_scope)

    def dependency(ctx: SecurityContext = Depends(get_security_context)) -> SecurityContext:
        if not ctx.has_scope(scope_val):
            metrics_registry.authz_denials_total.inc(scope=scope_val)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions: requires scope '{scope_val}'.",
            )
        return ctx

    return dependency


def require_management_scope(required_scope: Scope | str):
    """Factory enforcing DB-backed authentication (no legacy static keys) plus effective scope."""
    scope_val = required_scope.value if isinstance(required_scope, Scope) else str(required_scope)

    def dependency(ctx: SecurityContext = Depends(require_db_credential)) -> SecurityContext:
        if not ctx.has_scope(scope_val):
            metrics_registry.authz_denials_total.inc(scope=scope_val)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions: requires scope '{scope_val}'.",
            )
        return ctx

    return dependency


def require_superuser(
    ctx: SecurityContext = Depends(require_db_credential),
) -> SecurityContext:
    """Require an explicit DB-backed global system administrator credential."""
    if not ctx.is_superuser or not ctx.has_scope(Scope.SYSTEM_ADMIN.value):
        metrics_registry.authz_denials_total.inc(scope=Scope.SYSTEM_ADMIN.value)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Global system administrator privileges required.",
        )
    return ctx


def get_document_service(
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> DocumentService:
    """FastAPI dependency providing a DocumentService with request-scoped session."""
    return DocumentService(db=db, settings=settings)


def get_lexical_service(
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> LexicalRetrievalService:
    """FastAPI dependency providing a LexicalRetrievalService with request-scoped session."""
    return LexicalRetrievalService(db=db, settings=settings)


def get_reranker_provider_dep(
    settings: Settings = Depends(get_settings),
) -> RerankerProvider | None:
    """FastAPI dependency providing optional configured RerankerProvider."""
    return get_reranker_provider(settings)


def get_retrieval_service(
    db: Session = Depends(get_db_session),
    lexical_service: LexicalRetrievalService = Depends(get_lexical_service),
    reranker: RerankerProvider | None = Depends(get_reranker_provider_dep),
    settings: Settings = Depends(get_settings),
) -> RetrievalService:
    """FastAPI dependency providing a RetrievalService with request-scoped session."""
    return RetrievalService(
        db=db,
        lexical_service=lexical_service,
        reranker=reranker,
        settings=settings,
    )


def get_qa_service(
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
    settings: Settings = Depends(get_settings),
) -> QuestionAnsweringService:
    """FastAPI dependency providing a QuestionAnsweringService."""
    return QuestionAnsweringService(
        retrieval_service=retrieval_service,
        generation_provider=get_generation_provider(settings),
        settings=settings,
    )


def get_evaluation_service(
    db: Session = Depends(get_db_session),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
    qa_service: QuestionAnsweringService = Depends(get_qa_service),
    settings: Settings = Depends(get_settings),
) -> EvaluationService:
    """FastAPI dependency providing an EvaluationService."""
    return EvaluationService(
        db=db,
        retrieval_service=retrieval_service,
        qa_service=qa_service,
        settings=settings,
    )


def get_tenant_service(
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> TenantManagementService:
    """FastAPI dependency providing a TenantManagementService."""
    return TenantManagementService(db=db, settings=settings)
