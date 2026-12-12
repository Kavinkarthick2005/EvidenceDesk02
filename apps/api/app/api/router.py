"""Main API router combining route modules."""

from fastapi import APIRouter, Depends

from app.api.deps import require_admin_key, require_api_key
from app.api.routes import admin, documents, evaluation, health, metrics, qa, workspaces

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(metrics.router)
api_router.include_router(documents.router, dependencies=[Depends(require_api_key)])
api_router.include_router(qa.router, dependencies=[Depends(require_api_key)])
api_router.include_router(evaluation.router, dependencies=[Depends(require_admin_key)])
api_router.include_router(workspaces.router)
api_router.include_router(admin.router)
