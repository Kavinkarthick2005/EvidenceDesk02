"""SQLAlchemy engine and session factory configuration.

Connections are lazy: importing this module or creating engines does not
establish an immediate socket connection to PostgreSQL.
"""

from collections.abc import Generator
from contextlib import contextmanager
import threading
import time
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.metrics import metrics_registry


# Module-level holders for shared lazy engine and session factory
_state_lock = threading.Lock()
_shared_engine: Engine | None = None
_shared_session_factory: sessionmaker[Session] | None = None
_engines_by_url: dict[str, Engine] = {}
_session_factories_by_url: dict[str, sessionmaker[Session]] = {}


def _attach_pool_metrics(engine: Engine) -> Engine:
    """Attach lightweight connection checkout timing listeners to SQLAlchemy engine."""

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection: Any, connection_record: Any) -> None:
        connection_record._ed_checkout_start = time.perf_counter()

    @event.listens_for(engine, "checkout")
    def _on_checkout(dbapi_connection: Any, connection_record: Any, connection_proxy: Any) -> None:
        start = getattr(connection_record, "_ed_checkout_start", None)
        if start is not None:
            metrics_registry.db_pool_checkout_duration_seconds.observe(max(0.0, time.perf_counter() - start))
            connection_record._ed_checkout_start = None

    return engine


def create_db_engine(
    settings: Settings | None = None,
    echo: bool = False,
    **engine_kwargs: Any,
) -> Engine:
    """Create a new SQLAlchemy engine configured with application settings.

    Connections are created lazily upon first checkout by the connection pool.
    """
    if settings is None:
        settings = get_settings()

    poolclass = engine_kwargs.get("poolclass")
    if (
        "pool_timeout" not in engine_kwargs
        and settings.DATABASE_URL
        and settings.DATABASE_URL.startswith("postgresql")
        and (poolclass is None or getattr(poolclass, "__name__", "") not in ("NullPool", "StaticPool"))
    ):
        engine_kwargs["pool_timeout"] = float(settings.DB_POOL_CHECKOUT_TIMEOUT_SECONDS)

    engine = create_engine(
        settings.DATABASE_URL,
        echo=echo,
        pool_pre_ping=True,
        **engine_kwargs,
    )
    return _attach_pool_metrics(engine)


def create_session_factory(
    engine: Engine | None = None,
    settings: Settings | None = None,
) -> sessionmaker[Session]:
    """Create a sessionmaker factory bound to an engine."""
    if engine is None:
        engine = create_db_engine(settings=settings)

    return sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


def get_engine(settings: Settings | None = None) -> Engine:
    """Retrieve or lazily initialize a pooled SQLAlchemy engine.

    Reuses a single shared engine per unique DATABASE_URL so repeated HTTP
    requests and background workers share connection pools instead of creating
    unbounded engines.
    """
    global _shared_engine

    with _state_lock:
        if settings is None:
            if _shared_engine is None:
                default_settings = get_settings()
                default_url = default_settings.DATABASE_URL
                existing = _engines_by_url.get(default_url)
                if existing is None:
                    existing = create_db_engine(settings=default_settings)
                    _engines_by_url[default_url] = existing
                _shared_engine = existing
            return _shared_engine

        target_url = settings.DATABASE_URL
        if _shared_engine is not None and str(_shared_engine.url) == target_url:
            return _shared_engine

        engine = _engines_by_url.get(target_url)
        if engine is None:
            engine = create_db_engine(settings=settings)
            _engines_by_url[target_url] = engine
        return engine


def get_session_factory(
    engine: Engine | None = None,
    settings: Settings | None = None,
) -> sessionmaker[Session]:
    """Retrieve or lazily initialize a pooled sessionmaker factory.

    Reuses a single factory per unique engine/DATABASE_URL unless an explicit
    custom Engine instance is supplied.
    """
    global _shared_session_factory

    if engine is not None:
        return create_session_factory(engine=engine, settings=settings)

    if settings is None:
        with _state_lock:
            if _shared_session_factory is not None:
                return _shared_session_factory
        shared_engine = get_engine()
        with _state_lock:
            if _shared_session_factory is None:
                url_key = str(shared_engine.url)
                factory = _session_factories_by_url.get(url_key)
                if factory is None:
                    factory = create_session_factory(engine=shared_engine)
                    _session_factories_by_url[url_key] = factory
                _shared_session_factory = factory
            return _shared_session_factory

    target_engine = get_engine(settings=settings)
    target_url = settings.DATABASE_URL
    with _state_lock:
        factory = _session_factories_by_url.get(target_url)
        if factory is None:
            factory = create_session_factory(engine=target_engine)
            _session_factories_by_url[target_url] = factory
        return factory


def reset_db_state() -> None:
    """Dispose all cached engines and reset cached session factories.

    Useful for test isolation and clean application shutdown.
    """
    global _shared_engine, _shared_session_factory
    with _state_lock:
        disposed_ids: set[int] = set()
        if _shared_engine is not None:
            _shared_engine.dispose()
            disposed_ids.add(id(_shared_engine))
            _shared_engine = None

        for engine in _engines_by_url.values():
            if id(engine) not in disposed_ids:
                engine.dispose()
                disposed_ids.add(id(engine))

        _engines_by_url.clear()
        _session_factories_by_url.clear()
        _shared_session_factory = None


@event.listens_for(Session, "after_begin")
def _apply_statement_timeout_on_begin(session: Session, transaction: Any, connection: Any) -> None:
    """Apply per-transaction PostgreSQL statement_timeout whenever configured on session.info."""
    timeout_ms = session.info.get("statement_timeout_ms")
    if timeout_ms is not None and connection.dialect.name == "postgresql":
        connection.execute(text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))


@contextmanager
def session_scope(
    settings: Settings | None = None,
    *,
    statement_timeout_ms: int | None = None,
) -> Generator[Session, None, None]:
    """Context manager yielding an isolated session with guaranteed rollback on error and close."""
    session_factory = get_session_factory(settings=settings)
    session = session_factory()
    if statement_timeout_ms is not None:
        session.info["statement_timeout_ms"] = int(statement_timeout_ms)
    try:
        yield session
    except Exception:
        try:
            session.rollback()
        except Exception:
            pass
        raise
    finally:
        session.close()


def get_db(settings: Settings | None = None) -> Generator[Session, None, None]:
    """FastAPI dependency yielding an isolated SQLAlchemy database session.

    Reuses the pooled session factory to avoid recreating engine connection pools,
    rolls back uncommitted changes on exceptions, and guarantees session closure.
    """
    active_settings = settings or get_settings()
    session_factory = get_session_factory(settings=active_settings)
    session = session_factory()
    session.info["statement_timeout_ms"] = int(active_settings.DB_STATEMENT_TIMEOUT_MS)
    try:
        yield session
    except Exception:
        try:
            session.rollback()
        except Exception:
            pass
        raise
    finally:
        session.close()

