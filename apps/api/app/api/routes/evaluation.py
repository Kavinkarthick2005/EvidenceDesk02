"""Evaluation API route handlers."""

import uuid

from fastapi import APIRouter, Depends, Path, Query, status
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_evaluation_service
from app.evaluation.runner import EvaluationRunConfig, EvaluationRunReport
from app.schemas.evaluation import EvaluationRunListResponse
from app.services.evaluation import EvaluationService
from app.services.exceptions import EvaluationRunNotFoundError

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.post(
    "/run",
    response_model=EvaluationRunReport,
    status_code=status.HTTP_201_CREATED,
    summary="Execute and persist an evaluation run",
    description=(
        "Validates configuration, executes the evaluation runner across the selected "
        "dataset split, transactionally persists the run and case-level results, "
        "and returns the complete evaluation report."
    ),
)
async def execute_evaluation_run(
    config: EvaluationRunConfig,
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRunReport:
    """Execute evaluation run and persist results transactionally."""
    return await run_in_threadpool(
        service.execute_and_persist_run,
        config=config,
    )


@router.get(
    "/runs",
    response_model=EvaluationRunListResponse,
    status_code=status.HTTP_200_OK,
    summary="List persisted evaluation runs",
    description="Retrieve paginated evaluation runs with optional dataset, split, mode, and status filters.",
)
async def list_evaluation_runs(
    skip: int = Query(default=0, ge=0, description="Offset pagination index."),
    limit: int = Query(default=50, ge=1, le=100, description="Maximum runs to return per page."),
    dataset_id: str | None = Query(default=None, description="Filter by dataset identifier."),
    split: str | None = Query(default=None, description="Filter by partition ('dev', 'test', 'full')."),
    mode: str | None = Query(default=None, description="Filter by execution mode."),
    status_filter: str | None = Query(default=None, alias="status", description="Filter by status ('completed', 'failed')."),
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRunListResponse:
    """List evaluation runs matching query parameters."""
    items, total = await run_in_threadpool(
        service.list_runs,
        skip=skip,
        limit=limit,
        dataset_id=dataset_id,
        split=split,
        mode=mode,
        status=status_filter,
    )
    return EvaluationRunListResponse(
        items=items,
        total=total,
        skip=skip,
        limit=limit,
    )


@router.get(
    "/runs/{run_id}",
    response_model=EvaluationRunReport,
    status_code=status.HTTP_200_OK,
    summary="Retrieve one persisted evaluation run report",
    description="Fetch a complete evaluation report including configuration, metrics, and per-case results.",
)
async def get_evaluation_run(
    run_id: uuid.UUID = Path(description="UUID identifier of the evaluation run."),
    service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationRunReport:
    """Retrieve full evaluation report by run ID."""
    report = await run_in_threadpool(service.get_run_report, run_id=run_id)
    if report is None:
        raise EvaluationRunNotFoundError(f"Evaluation run '{run_id}' not found.")
    return report
