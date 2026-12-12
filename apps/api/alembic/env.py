"""Alembic environment configuration for EvidenceDesk API migrations."""

from logging.config import fileConfig
import os
from pathlib import Path
import sys

from alembic import context
import sqlalchemy as sa
from sqlalchemy import pool

# Ensure apps/api is in sys.path so app modules can be imported
API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import create_db_engine
import app.models  # noqa: F401

config = context.config

if config.config_file_name is not None and not os.getenv("PYTEST_CURRENT_TEST"):
    fileConfig(config.config_file_name, disable_existing_loggers=False)


def validate_target_url(raw_url: str) -> str:
    """Fail-closed guard ensuring migration safety across development, test, and evaluation environments.

    Guarantees:
    1. 'evidencedesk_eval' can NEVER be migrated under any circumstances (frozen evaluation data).
    2. During test execution (when PYTEST_CURRENT_TEST is set, TEST_ISOLATION_GUARD is set, or
       APP_ENV == 'test'), migrations MUST target a dedicated test database ending with '_test'
       (e.g. 'evidencedesk_test'). Targeting 'evidencedesk' during tests is strictly rejected.
    """
    try:
        parsed = sa.engine.make_url(raw_url)
    except Exception as err:
        raise RuntimeError(f"CRITICAL SAFETY VIOLATION: Malformed database URL: {err}") from err

    db_name = parsed.database or ""

    if db_name == "evidencedesk_eval":
        raise RuntimeError(
            "CRITICAL SAFETY VIOLATION: Migrations against 'evidencedesk_eval' are strictly forbidden. "
            "Evaluation data is frozen and permanent."
        )

    is_testing = (
        "PYTEST_CURRENT_TEST" in os.environ
        or os.getenv("TEST_ISOLATION_GUARD") == "1"
        or os.getenv("APP_ENV") == "test"
    )
    if is_testing and not db_name.endswith("_test"):
        raise RuntimeError(
            f"CRITICAL SAFETY VIOLATION: Migrations during tests must target a database ending with '_test', "
            f"got '{db_name}'. Development database 'evidencedesk' is strictly protected from test execution."
        )

    return raw_url


def get_target_url() -> str:
    """Resolve target migration database URL, preferring explicit migration credentials.

    During test execution, never falls back to development `DATABASE_URL` or `MIGRATION_DATABASE_URL`
    unless explicitly validated as a `*_test` database.
    """
    url = config.get_main_option("sqlalchemy.url")
    if url and not url.startswith("driver://"):
        return validate_target_url(url)

    is_testing = (
        "PYTEST_CURRENT_TEST" in os.environ
        or os.getenv("TEST_ISOLATION_GUARD") == "1"
        or os.getenv("APP_ENV") == "test"
    )
    if is_testing:
        for env_key in ("TEST_MIGRATION_DATABASE_URL", "MIGRATION_DATABASE_URL", "TEST_DATABASE_URL", "DATABASE_URL"):
            val = os.getenv(env_key, "").strip()
            if val:
                return validate_target_url(val)
        raise RuntimeError(
            "CRITICAL SAFETY VIOLATION: Test migration target missing. Set TEST_MIGRATION_DATABASE_URL "
            "or TEST_DATABASE_URL pointing to a '*_test' database."
        )

    for env_key in ("MIGRATION_DATABASE_URL", "DATABASE_URL"):
        val = os.getenv(env_key, "").strip()
        if val:
            return validate_target_url(val)
    return validate_target_url(get_settings().resolved_migration_database_url)


# Resolve database URL dynamically
target_url = get_target_url()
config.set_main_option("sqlalchemy.url", target_url)

# Expose metadata for autogenerate support
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = get_target_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    connection = config.attributes.get("connection", None)
    if connection is not None:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    target_url = get_target_url()
    migration_settings = Settings(DATABASE_URL=target_url, _env_file=None)
    connectable = create_db_engine(settings=migration_settings, poolclass=pool.NullPool)

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
