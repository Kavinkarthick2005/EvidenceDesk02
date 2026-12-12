"""FastAPI application factory and instance with security, durable worker lifespan, and observability middleware."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sqlalchemy as sa
from sqlalchemy.exc import SQLAlchemyError

from app.api.errors import register_exception_handlers
from app.api.middleware import RequestIDFilter, RequestIDMiddleware
from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging as _configure_structured_logging
from app.core.resource_protection import (
    BoundedTokenBucketLimiter,
    DiskReservationManager,
    GenerationConcurrencyLimiter,
)
from app.db.roles import verify_runtime_database_privileges
from app.db.session import get_db, reset_db_state, session_scope
from app.models.document import DocumentStatus
from app.services.ingestion_queue import IngestionJobQueueService
from app.services.ingestion_worker import IngestionWorkerManager

logger = logging.getLogger(__name__)


def configure_logging(settings: Settings | None = None) -> None:
    """Configure structured/readable root logging with request and worker correlation filters."""
    cfg = settings or get_settings()
    _configure_structured_logging(
        log_level=cfg.APP_LOG_LEVEL,
        log_format=cfg.LOG_FORMAT,
        app_env=cfg.APP_ENV,
    )


def _run_startup_stale_job_recovery(app: FastAPI) -> bool:
    """Recover expired durable job leases and legacy pre-queue orphan documents at startup.

    Returns True if the database is reachable and `ingestion_jobs` table is initialized,
    False otherwise (allowing worker startup to skip gracefully in DB-less unit tests).
    """
    settings_provider = app.dependency_overrides.get(get_settings, get_settings)
    settings = settings_provider()

    if get_db in app.dependency_overrides:
        # Check whether the test override uses SQLite (e.g. unit tests) vs real PostgreSQL
        try:
            gen = app.dependency_overrides[get_db]()
            ovr_sess = next(gen)
            try:
                is_sqlite = bool(ovr_sess.get_bind().dialect.name == "sqlite")
            finally:
                try:
                    next(gen, None)
                except StopIteration:
                    pass
            if is_sqlite:
                return False
        except Exception:
            return False

    try:
        with session_scope(settings=settings) as session:
            bind = session.get_bind()
            insp = sa.inspect(bind)
            has_docs = insp.has_table("documents")
            has_jobs = insp.has_table("ingestion_jobs")
            if not has_docs:
                return False

            if settings.INGESTION_STALE_RECOVERY_ENABLED:
                queue_svc = IngestionJobQueueService(session)
                if has_jobs:
                    recovered_jobs = queue_svc.recover_expired_leases(
                        base_delay_seconds=settings.INGESTION_RETRY_BASE_DELAY_SECONDS,
                        max_delay_seconds=settings.INGESTION_RETRY_MAX_DELAY_SECONDS,
                        limit=100,
                    )
                    if recovered_jobs:
                        logger.warning(
                            "Startup recovery transitioned %d expired durable ingestion job(s).",
                            len(recovered_jobs),
                        )

                legacy_ids = queue_svc.recover_orphan_legacy_documents(
                    lease_timeout_seconds=settings.INGESTION_LEASE_TIMEOUT_SECONDS,
                    target_status=DocumentStatus.FAILED,
                )
                if legacy_ids:
                    logger.warning(
                        "Startup orphan recovery transitioned %d legacy pre-queue PROCESSING document(s) to FAILED.",
                        len(legacy_ids),
                    )
            return has_jobs
    except SQLAlchemyError as exc:
        logger.warning(
            "Startup stale-job recovery skipped because database is unavailable or uninitialized: %s",
            type(exc).__name__,
        )
        return False
    except Exception as exc:
        logger.error("Unexpected error during startup stale-job recovery: %s", exc, exc_info=True)
        return False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context for startup validation, recovery, durable worker, and shutdown."""
    settings_provider = app.dependency_overrides.get(get_settings, get_settings)
    settings = settings_provider()
    _ = settings.auth_is_active
    configure_logging(settings)
    verify_runtime_database_privileges(settings)

    db_ready_for_worker = _run_startup_stale_job_recovery(app)
    worker: IngestionWorkerManager | None = None
    if settings.INGESTION_WORKER_ENABLED and db_ready_for_worker:
        worker = IngestionWorkerManager(settings=settings)
        app.state.ingestion_worker = worker
        await worker.start()
    else:
        app.state.ingestion_worker = None

    try:
        yield
    finally:
        if worker is not None:
            await worker.stop()
            app.state.ingestion_worker = None
        gen_limiter = getattr(app.state, "generation_limiter", None)
        if gen_limiter is not None:
            gen_limiter.shutdown(wait=False)
        reset_db_state()


def create_app() -> FastAPI:
    """Create and configure an EvidenceDesk FastAPI application instance."""
    settings = get_settings()

    configure_logging(settings)

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    app.state.rate_limiter = BoundedTokenBucketLimiter(max_buckets=settings.RATE_LIMIT_MAX_BUCKETS)
    app.state.generation_limiter = GenerationConcurrencyLimiter(
        max_concurrent=settings.MAX_CONCURRENT_GENERATIONS,
        max_pending=settings.MAX_PENDING_GENERATIONS,
    )
    app.state.disk_reservations = DiskReservationManager()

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
