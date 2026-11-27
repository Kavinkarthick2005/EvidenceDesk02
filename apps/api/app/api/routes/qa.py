"""Question Answering (QA) API route handlers."""

from fastapi import APIRouter, Depends, status
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_qa_service, require_scope
from app.auth.permissions import Scope
from app.auth.schemas import SecurityContext
from app.schemas.qa import QARequest, QAResponse
from app.services.qa import QuestionAnsweringService

router = APIRouter(prefix="/qa", tags=["qa"])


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
    request: QARequest,
    ctx: SecurityContext = Depends(require_scope(Scope.QA_ANSWER)),
    service: QuestionAnsweringService = Depends(get_qa_service),
) -> QAResponse:
    """Handle question answering request with evidence retrieval and citation verification."""
    qa_kwargs = {
        "query": request.query,
        "top_k": request.top_k,
        "document_ids": request.document_ids,
        "score_threshold": request.score_threshold,
        "strategy": request.strategy,
        "rerank": request.rerank,
        "workspace_id": ctx.workspace_id,
    }
    if request.fusion_alpha is not None:
        qa_kwargs["fusion_alpha"] = request.fusion_alpha
    if request.reranker_abstention_threshold is not None:
        qa_kwargs["reranker_abstention_threshold"] = request.reranker_abstention_threshold

    return await run_in_threadpool(
        service.answer_question,
        **qa_kwargs,
    )
