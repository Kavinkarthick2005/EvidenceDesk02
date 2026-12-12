"""Authorized Prometheus metrics exposition endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_db_session, require_superuser
from app.auth.schemas import SecurityContext
from app.core.config import Settings, get_settings
from app.core.metrics import metrics_registry

router = APIRouter(tags=["observability"])


@router.get(
    "/metrics",
    status_code=status.HTTP_200_OK,
    summary="Prometheus operational metrics",
    description="Exposes process-local Prometheus metrics to authorized global administrators when enabled.",
)
def get_metrics(
    ctx: SecurityContext = Depends(require_superuser),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Expose Prometheus v0.0.4 metrics to global superusers when endpoint is enabled."""
    _ = ctx
    if not settings.resolved_metrics_endpoint_enabled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Metrics endpoint is disabled.",
        )

    if settings.METRICS_ENABLED:
        metrics_registry.refresh_cached_snapshots(settings, db_session=db)

    payload = metrics_registry.render_prometheus()
    return Response(
        content=payload,
        media_type="text/plain; version=0.0.4; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )
