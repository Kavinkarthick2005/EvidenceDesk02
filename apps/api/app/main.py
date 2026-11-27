"""FastAPI application factory and instance with security and observability middleware."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.errors import register_exception_handlers
from app.api.middleware import RequestIDFilter, RequestIDMiddleware
from app.api.router import api_router
from app.core.config import get_settings


def configure_logging() -> None:
    """Ensure root logger attaches RequestIDFilter for correlation tracing."""
    root_logger = logging.getLogger()
    has_filter = any(isinstance(f, RequestIDFilter) for f in root_logger.filters)
    if not has_filter:
        req_filter = RequestIDFilter()
        root_logger.addFilter(req_filter)
        for handler in root_logger.handlers:
            handler.addFilter(req_filter)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context for startup validation and graceful shutdown."""
    settings = get_settings()
    # Eagerly validate security configuration on startup
    _ = settings.auth_is_active
    configure_logging()
    yield


def create_app() -> FastAPI:
    """Create and configure an EvidenceDesk FastAPI application instance."""
    settings = get_settings()

    configure_logging()

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # 1. Observability middleware: Request IDs and correlation tracing
    app.add_middleware(RequestIDMiddleware)

    # 2. Security middleware: Cross-Origin Resource Sharing (CORS)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    # 3. Domain and observability exception handlers
    register_exception_handlers(app)

    # 4. Route registration with explicit security dependencies
    app.include_router(api_router)

    return app


app = create_app()
