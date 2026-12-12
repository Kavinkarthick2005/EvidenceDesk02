"""Tests for request correlation IDs, logging filters, and error sanitization."""

import logging
from unittest.mock import MagicMock
import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

from app.api.deps import get_db_session, get_document_service
from app.api.middleware import RequestIDFilter, get_current_request_id, request_id_ctx_var
from app.core.config import Settings, get_settings
from app.main import create_app
from app.services.exceptions import DocumentNotFoundError


@pytest.fixture
def obs_client() -> TestClient:
    """Provide a TestClient for testing observability and middleware."""
    app = create_app()
    # Add a route that raises an unhandled error to test sanitization
    test_router = APIRouter()

    @test_router.get("/test/crash")
    def crash_endpoint() -> None:
        raise RuntimeError("Internal database secret password=hideme failed!")

    app.include_router(test_router)

    # Mock document service so 404 testing does not hit a live database
    mock_doc_service = MagicMock()
    mock_doc_service.get_document.side_effect = DocumentNotFoundError("Document not found.")
    app.dependency_overrides[get_document_service] = lambda: mock_doc_service

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


class TestRequestObservability:
    """Verify request tracing, correlation headers, and error handling."""

    def test_request_id_generated_when_omitted(self, obs_client: TestClient) -> None:
        """When client sends no X-Request-ID, the middleware generates a UUID."""
        resp = obs_client.get("/health")
        assert resp.status_code == 200
        req_id = resp.headers.get("X-Request-ID")
        assert req_id is not None
        assert len(req_id) >= 32

    def test_request_id_preserved_when_safe(self, obs_client: TestClient) -> None:
        """A safe client-supplied X-Request-ID is preserved across response headers."""
        custom_id = "client-trace-abc-123.test"
        resp = obs_client.get("/health", headers={"X-Request-ID": custom_id})
        assert resp.status_code == 200
        assert resp.headers.get("X-Request-ID") == custom_id

    def test_malformed_request_id_replaced(self, obs_client: TestClient) -> None:
        """Malformed or oversized X-Request-ID headers are discarded in favor of a clean UUID."""
        malformed_id = "bad id with spaces and invalid chars \x00"
        resp = obs_client.get("/health", headers={"X-Request-ID": malformed_id})
        assert resp.status_code == 200
        assigned_id = resp.headers.get("X-Request-ID")
        assert assigned_id != malformed_id
        assert " " not in assigned_id

    def test_correlation_id_in_404_error_response(self, obs_client: TestClient) -> None:
        """Domain error responses include X-Request-ID and request_id field in payload."""
        resp = obs_client.get(
            "/documents/00000000-0000-0000-0000-000000000000",
            headers={"X-Request-ID": "err-trace-404"},
        )
        assert resp.status_code == 404
        assert resp.headers.get("X-Request-ID") == "err-trace-404"
        data = resp.json()
        assert data.get("request_id") == "err-trace-404"
        assert "detail" in data

    def test_unhandled_exception_sanitization(self, obs_client: TestClient) -> None:
        """Unhandled exceptions return sanitized 500 without leaking stack traces or internal secrets."""
        resp = obs_client.get("/test/crash", headers={"X-Request-ID": "crash-trace-500"})
        assert resp.status_code == 500
        assert resp.headers.get("X-Request-ID") == "crash-trace-500"

        data = resp.json()
        assert data["detail"] == "An internal server error occurred."
        assert data["request_id"] == "crash-trace-500"
        # Secrets in the exception must NOT appear in HTTP response
        assert "hideme" not in resp.text
        assert "RuntimeError" not in resp.text

    def test_request_id_logging_filter(self) -> None:
        """RequestIDFilter properly extracts active correlation ID from contextvar."""
        req_filter = RequestIDFilter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="test message",
            args=(),
            exc_info=None,
        )

        # Outside request context -> default '-'
        req_filter.filter(record)
        assert record.request_id == "-"

        # Inside request context
        token = request_id_ctx_var.set("trace-ctx-999")
        try:
            record2 = logging.LogRecord(
                name="test",
                level=logging.INFO,
                pathname=__file__,
                lineno=12,
                msg="test message 2",
                args=(),
                exc_info=None,
            )
            req_filter.filter(record2)
            assert record2.request_id == "trace-ctx-999"
        finally:
            request_id_ctx_var.reset(token)

    def test_cors_middleware_headers(self, obs_client: TestClient) -> None:
        """CORS headers are returned on preflight and regular requests, exposing X-Request-ID."""
        # 1. Preflight OPTIONS request
        resp_options = obs_client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp_options.status_code == 200
        assert resp_options.headers.get("access-control-allow-origin") == "http://localhost:3000"

        # 2. Regular GET request includes expose-headers
        resp_get = obs_client.get(
            "/health",
            headers={"Origin": "http://localhost:3000"},
        )
        assert resp_get.status_code == 200
        assert resp_get.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert "X-Request-ID" in resp_get.headers.get("access-control-expose-headers", "")

    def test_readiness_probe_success(self, obs_client: TestClient) -> None:
        """Readiness probe returns 200 when database connectivity succeeds."""
        mock_session = MagicMock()
        obs_client.app.dependency_overrides[get_db_session] = lambda: mock_session
        obs_client.app.dependency_overrides[get_settings] = lambda: Settings(
            EXPECTED_ALEMBIC_REVISION=None,
            _env_file=None,
        )

        resp = obs_client.get("/ready")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        assert data["database"] == "connected"

    def test_readiness_probe_failure(self, obs_client: TestClient) -> None:
        """Readiness probe returns 503 when database connectivity fails."""
        mock_session = MagicMock()
        mock_session.execute.side_effect = RuntimeError("Database offline")
        obs_client.app.dependency_overrides[get_db_session] = lambda: mock_session

        resp = obs_client.get("/ready")
        assert resp.status_code == 503
        assert "database connectivity check failed" in resp.json()["detail"]
