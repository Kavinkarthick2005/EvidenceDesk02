"""Health and readiness check route handlers."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.core.config import Settings, get_settings
from app.schemas.health import HealthResponse, ReadinessResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Service liveness probe",
    description="Returns service liveness status and application metadata.",
)
def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service liveness status and basic application details."""
    return HealthResponse(
        status="ok",
        app=settings.APP_NAME,
        environment=settings.APP_ENV,
        version=settings.VERSION,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    status_code=status.HTTP_200_OK,
    summary="Service readiness probe",
    description="Verifies downstream database connectivity and service readiness.",
)
def get_readiness(
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> ReadinessResponse:
    """Verify operational readiness by checking PostgreSQL database connectivity and optional schema revision."""
    try:
        db.execute(sa.text("SELECT 1"))
    except Exception as exc:
        logger.error("Readiness probe failed: unable to connect to database.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service unavailable: database connectivity check failed.",
        ) from exc

    expected_rev = (settings.EXPECTED_ALEMBIC_REVISION or "").strip()
    if expected_rev:
        try:
            actual_rev = db.execute(sa.text("SELECT version_num FROM alembic_version LIMIT 1")).scalar_one_or_none()
        except Exception as exc:
            logger.error("Readiness probe failed: unable to verify schema revision.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service unavailable: schema revision check failed.",
            ) from exc
        if actual_rev != expected_rev:
            logger.warning(
                "Readiness probe failed: schema revision mismatch (expected=%s, actual=%s).",
                expected_rev,
                actual_rev,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service unavailable: incompatible database schema revision.",
            )

    return ReadinessResponse(
        status="ready",
        database="connected",
        app=settings.APP_NAME,
        environment=settings.APP_ENV,
        version=settings.VERSION,
    )
