"""Question Answering (QA) API route handlers."""

import inspect
from typing import Any

from fastapi import APIRouter, Depends, Request, status

from app.api.deps import get_db, get_db_session, get_qa_service, get_retrieval_service, require_scope
from app.auth.permissions import Scope
from app.auth.schemas import SecurityContext
from app.core.config import Settings, get_settings
from app.core.resource_protection import GenerationConcurrencyLimiter
from app.db.session import session_scope
from app.generation import get_generation_provider
from app.reranking import get_reranker_provider
from app.schemas.qa import QARequest, QAResponse
from app.services.lexical import LexicalRetrievalService
from app.services.qa import QuestionAnsweringService
from app.services.retrieval import RetrievalService

router = APIRouter(prefix="/qa", tags=["qa"])


def _execute_qa_isolated(settings: Settings, qa_kwargs: dict[str, Any]) -> QAResponse:
    """Execute QA inside the worker thread with a thread-local DB session.

    Prevents timed-out or cancelled executor work from touching a closed
    request-scoped SQLAlchemy session.
    """
    with session_scope(
        settings=settings,
        statement_timeout_ms=settings.DB_STATEMENT_TIMEOUT_MS,
    ) as db:
        lexical_service = LexicalRetrievalService(db=db, settings=settings)
        reranker = get_reranker_provider(settings)
        retrieval_service = RetrievalService(
            db=db,
            lexical_service=lexical_service,
            reranker=reranker,
            settings=settings,
        )
        qa_service = QuestionAnsweringService(
            retrieval_service=retrieval_service,
            generation_provider=get_generation_provider(settings),
            settings=settings,
        )
        return qa_service.answer_question(**qa_kwargs)


@router.post(
    "/answer",
    response_model=QAResponse,
    status_code=status.HTTP_200_OK,
    summary="Answer a question using grounded document evidence",
    description=(
        "Accepts a natural language question, retrieves relevant passage chunks "
        "isolated to the caller's active workspace, generates an evidence-grounded answer, "
        "and validates citation integrity. Returns an explicit abstention if evidence is missing "
        "or citations are invalid."
    ),
)
async def answer_question(
    http_request: Request,
    payload: QARequest,
    ctx: SecurityContext = Depends(require_scope(Scope.QA_ANSWER)),
    settings: Settings = Depends(get_settings),
) -> QAResponse:
    """Handle question answering request with bounded generation concurrency and timeouts."""
    qa_kwargs = {
        "query": payload.query,
        "top_k": payload.top_k,
        "document_ids": payload.document_ids,
        "score_threshold": payload.score_threshold,
        "strategy": payload.strategy,
        "rerank": payload.rerank,
        "workspace_id": ctx.workspace_id,
    }
    if payload.fusion_alpha is not None:
        qa_kwargs["fusion_alpha"] = payload.fusion_alpha
    if payload.reranker_abstention_threshold is not None:
        qa_kwargs["reranker_abstention_threshold"] = payload.reranker_abstention_threshold

    gen_limiter = getattr(http_request.app.state, "generation_limiter", None)
    if gen_limiter is None:
        gen_limiter = GenerationConcurrencyLimiter(
            max_concurrent=settings.MAX_CONCURRENT_GENERATIONS,
            max_pending=settings.MAX_PENDING_GENERATIONS,
        )
        http_request.app.state.generation_limiter = gen_limiter

    overrides = http_request.app.dependency_overrides
    override_fn = overrides.get(get_qa_service)
    if override_fn is not None:
        override_service = override_fn()
        return await gen_limiter.run(
            override_service.answer_question,
            wait_timeout=settings.GENERATION_ADMISSION_TIMEOUT_SECONDS,
            exec_timeout=settings.QA_OVERALL_TIMEOUT_SECONDS,
            **qa_kwargs,
        )

    if get_retrieval_service in overrides or get_db_session in overrides or get_db in overrides:
        # Honor test dependency overrides (e.g., savepoint-isolated sessions / custom embedders)
        def _run_with_test_overrides() -> QAResponse:
            opened_gens: list[Any] = []

            def _resolve_dep(dep_fn: Any) -> Any:
                target = overrides.get(dep_fn, dep_fn)
                if target is get_settings:
                    return settings
                sig = inspect.signature(target)
                kw: dict[str, Any] = {}
                for pname, param in sig.parameters.items():
                    sub_dep = getattr(param.default, "dependency", None)
                    if sub_dep is not None:
                        kw[pname] = _resolve_dep(sub_dep)
                res = target(**kw)
                if hasattr(res, "__next__"):
                    opened_gens.append(res)
                    return next(res)
                return res

            try:
                if get_retrieval_service in overrides:
                    retrieval_svc = _resolve_dep(get_retrieval_service)
                else:
                    db_dep = get_db_session if get_db_session in overrides else get_db
                    db = _resolve_dep(db_dep)
                    retrieval_svc = RetrievalService(
                        db=db,
                        lexical_service=LexicalRetrievalService(db=db, settings=settings),
                        reranker=get_reranker_provider(settings),
                        settings=settings,
                    )
                qa_svc = QuestionAnsweringService(
                    retrieval_service=retrieval_svc,
                    generation_provider=get_generation_provider(settings),
                    settings=settings,
                )
                return qa_svc.answer_question(**qa_kwargs)
            finally:
                for gen in reversed(opened_gens):
                    if hasattr(gen, "close"):
                        gen.close()

        return await gen_limiter.run(
            _run_with_test_overrides,
            wait_timeout=settings.GENERATION_ADMISSION_TIMEOUT_SECONDS,
            exec_timeout=settings.QA_OVERALL_TIMEOUT_SECONDS,
        )

    return await gen_limiter.run(
        _execute_qa_isolated,
        settings,
        qa_kwargs,
        wait_timeout=settings.GENERATION_ADMISSION_TIMEOUT_SECONDS,
        exec_timeout=settings.QA_OVERALL_TIMEOUT_SECONDS,
    )
