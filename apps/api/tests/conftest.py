"""Pytest fixtures for API testing."""

from collections.abc import Generator
import os
from pathlib import Path
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url

# Ensure apps/api directory is on sys.path for direct imports
API_ROOT = Path(__file__).resolve().parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.config import Settings, get_settings
from app.embeddings import reset_embedding_state
from app.main import create_app
from app.storage import reset_storage_state


def get_isolated_test_database_url() -> str:
    """Resolve and strictly validate the isolated PostgreSQL test database URL.

    Guarantees:
    1. Tests CANNOT run against 'evidencedesk' (development) or 'evidencedesk_eval' (evaluation).
    2. Target database MUST be explicitly identified and end with '_test' (e.g. 'evidencedesk_test').
    3. Prevents silent fallback to a development database.

    Raises:
        RuntimeError: If no test database URL is explicitly configured, or if the
            configured URL targets a non-test database (e.g. evidencedesk or evidencedesk_eval).
    """
    raw_url = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")
    if not raw_url:
        raise RuntimeError(
            "CRITICAL SAFETY VIOLATION: Acceptance and PostgreSQL integration tests require an "
            "explicitly configured isolated test database. Neither TEST_DATABASE_URL nor a valid "
            "DATABASE_URL ending with '_test' was set. Execution against development or evaluation "
            "databases is strictly forbidden."
        )

    try:
        parsed = make_url(raw_url)
    except Exception as err:
        raise RuntimeError(
            f"CRITICAL SAFETY VIOLATION: Invalid database URL format '{raw_url}': {err}"
        ) from err

    db_name = parsed.database or ""

    if db_name in ("evidencedesk", "evidencedesk_eval"):
        raise RuntimeError(
            f"CRITICAL SAFETY VIOLATION: Tests are strictly forbidden from running against '{db_name}'. "
            "A dedicated test database ending with '_test' (e.g. 'evidencedesk_test') must be used."
        )

    if not db_name.endswith("_test"):
        raise RuntimeError(
            f"CRITICAL SAFETY VIOLATION: Test database '{db_name}' must end with '_test' "
            "(e.g. 'evidencedesk_test') to guarantee environmental isolation."
        )

    # On Windows, 'localhost' resolves to IPv6 (::1) which causes a 130-second TCP connect timeout
    # against Docker Desktop containers bound only to IPv4 (127.0.0.1). Normalize localhost to 127.0.0.1.
    if parsed.host == "localhost":
        parsed = parsed.set(host="127.0.0.1")
        raw_url = parsed.render_as_string(hide_password=False)

    os.environ["TEST_ISOLATION_GUARD"] = "1"
    os.environ["DATABASE_URL"] = raw_url
    return raw_url


@pytest.fixture(autouse=True)
def isolate_env() -> Generator[None, None, None]:
    """Ensure tests run in isolation and clear get_settings, storage, and embedding caches."""
    get_settings.cache_clear()
    reset_storage_state()
    reset_embedding_state()
    yield
    get_settings.cache_clear()
    reset_storage_state()
    reset_embedding_state()


@pytest.fixture
def app() -> FastAPI:
    """Provide a fresh FastAPI application instance isolated from external .env files."""
    app_instance = create_app()
    clean_settings = Settings(_env_file=None)
    app_instance.dependency_overrides[get_settings] = lambda: clean_settings
    return app_instance


@pytest.fixture
def client(app: FastAPI) -> Generator[TestClient, None, None]:
    """Provide a TestClient instance for issuing test requests."""
    with TestClient(app) as test_client:
        yield test_client

