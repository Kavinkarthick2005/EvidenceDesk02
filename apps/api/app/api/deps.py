"""FastAPI route dependencies."""

from collections.abc import Generator
import hmac
import logging
import uuid

from fastapi import Depends, Header, HTTPException, status
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.auth.permissions import Scope, WorkspaceRole, get_effective_scopes
from app.auth.schemas import SecurityContext
from app.auth.service import AuthenticationError, authenticate_api_key
from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.generation import get_generation_provider
from app.models.user import DEFAULT_SYSTEM_USER_ID
from app.models.workspace import DEFAULT_WORKSPACE_ID, WorkspaceMember
from app.reranking import RerankerProvider, get_reranker_provider
from app.services.document import DocumentService
from app.services.evaluation import EvaluationService
from app.services.lexical import LexicalRetrievalService
from app.services.qa import QuestionAnsweringService
from app.services.retrieval import RetrievalService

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


def get_security_context(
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
        )
        return _apply_workspace_header_override(ctx, x_workspace_id, db)

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Static ADMIN_API_KEY check
    if settings.ADMIN_API_KEY and hmac.compare_digest(api_key, settings.ADMIN_API_KEY):
        ctx = SecurityContext(
            user_id=DEFAULT_SYSTEM_USER_ID,
            workspace_id=DEFAULT_WORKSPACE_ID,
            role=WorkspaceRole.OWNER.value,
            effective_scopes=[s.value for s in Scope],
            is_superuser=True,
        )
        return _apply_workspace_header_override(ctx, x_workspace_id, db)

    # Static API_KEY check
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
        )
        return _apply_workspace_header_override(ctx, x_workspace_id, db)

    # Dynamic database-backed API key check
    try:
        ctx = authenticate_api_key(db, api_key)
    except AuthenticationError:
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

    return _apply_workspace_header_override(ctx, x_workspace_id, db)


def _apply_workspace_header_override(
    ctx: SecurityContext,
    x_workspace_id: str | None,
    db: Session,
) -> SecurityContext:
    """Validate and optionally apply client-supplied X-Workspace-Id header.

    Fails closed:
    - If caller is not superuser, rejecting attempts to access other workspaces
      if key is bound to a specific workspace or user has no active membership.
    """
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

    if ctx.is_superuser:
        return SecurityContext(
            user_id=ctx.user_id,
            workspace_id=target_ws_id,
            role=ctx.role,
            effective_scopes=ctx.effective_scopes,
            is_superuser=True,
            api_key_id=ctx.api_key_id,
        )

    # For standard users, verify active membership in target workspace
    member = db.execute(
        sa.select(WorkspaceMember).where(
            WorkspaceMember.user_id == ctx.user_id,
            WorkspaceMember.workspace_id == target_ws_id,
            WorkspaceMember.is_active.is_(True),
        )
    ).scalar_one_or_none()

    if member is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: User has no active membership in requested workspace.",
        )

    # Reject if API key is bound to a different workspace
    if ctx.api_key_id is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: API key is bound to a different workspace.",
        )

    return SecurityContext(
        user_id=ctx.user_id,
        workspace_id=target_ws_id,
        role=member.role,
        effective_scopes=get_effective_scopes(member.role, ctx.effective_scopes),
        is_superuser=False,
        api_key_id=ctx.api_key_id,
    )


def require_api_key(
    ctx: SecurityContext = Depends(get_security_context),
) -> SecurityContext:
    """Validate client or administrative credentials and return verified SecurityContext."""
    return ctx


def require_admin_key(
    ctx: SecurityContext = Depends(get_security_context),
) -> SecurityContext:
    """Validate administrative credentials for sensitive operations (e.g. evaluation runs).

    Rejects standard client API keys without administrative privileges with HTTP 403 Forbidden.
    """
    if (
        ctx.is_superuser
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
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions: requires scope '{scope_val}'.",
            )
        return ctx

    return dependency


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
