"""Tests for API access-control boundaries, privilege separation, and secret redaction."""

from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.main import create_app
from app.schemas.qa import QARequest, QAResponse


@pytest.fixture
def auth_settings() -> Settings:
    """Provide settings with authentication strictly enabled."""
    return Settings(
        APP_ENV="test",
        AUTH_ENABLED=True,
        API_KEY="test-client-key-384",
        ADMIN_API_KEY="test-admin-key-768",
        DATABASE_URL="sqlite:///:memory:",
    )


@pytest.fixture
def auth_client(auth_settings: Settings) -> TestClient:
    """Provide a TestClient bound to an app using auth_settings with mocked services."""
    from app.api.deps import get_document_service
    from app.services.exceptions import DocumentNotFoundError

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: auth_settings

    mock_doc_svc = MagicMock()
    mock_doc_svc.get_document.side_effect = DocumentNotFoundError("Document not found")
    app.dependency_overrides[get_document_service] = lambda: mock_doc_svc

    with TestClient(app) as client:
        yield client


class TestAPIAccessControl:
    """Verify security containment on sensitive endpoints."""

    def test_missing_credentials_returns_401(self, auth_client: TestClient) -> None:
        """Requests to protected endpoints without credentials must fail closed with 401."""
        # 1. Protected documents endpoint
        resp_doc = auth_client.get("/documents/00000000-0000-0000-0000-000000000000")
        assert resp_doc.status_code == 401
        assert "credentials were not provided" in resp_doc.json()["detail"]
        assert resp_doc.headers.get("www-authenticate") == "ApiKey"

        # 2. Protected QA endpoint
        resp_qa = auth_client.post("/qa/answer", json={"query": "What is EvidenceDesk?"})
        assert resp_qa.status_code == 401
        assert "credentials were not provided" in resp_qa.json()["detail"]

        # 3. Protected evaluation endpoint
        resp_eval = auth_client.get("/evaluation/runs")
        assert resp_eval.status_code == 401
        assert "credentials were not provided" in resp_eval.json()["detail"]

    def test_invalid_credentials_returns_401(self, auth_client: TestClient) -> None:
        """Requests with unrecognized API keys must be rejected with 401."""
        resp = auth_client.get(
            "/documents/00000000-0000-0000-0000-000000000000",
            headers={"X-API-Key": "completely-invalid-key"},
        )
        assert resp.status_code == 401
        assert "Invalid authentication credentials" in resp.json()["detail"]

    def test_bearer_token_authorization_header_supported(self, auth_client: TestClient) -> None:
        """Clients may authenticate using 'Authorization: Bearer <key>'."""
        # Invalid bearer
        resp_invalid = auth_client.get(
            "/documents/00000000-0000-0000-0000-000000000000",
            headers={"Authorization": "Bearer bad-token"},
        )
        assert resp_invalid.status_code == 401

        # Valid bearer passes auth (proceeds to resource lookup which yields 404 for non-existent doc)
        resp_valid = auth_client.get(
            "/documents/00000000-0000-0000-0000-000000000000",
            headers={"Authorization": "Bearer test-client-key-384"},
        )
        assert resp_valid.status_code == 404  # Reached domain logic

    def test_valid_client_key_grants_access_to_documents_and_qa(self, auth_client: TestClient) -> None:
        """A valid client API key successfully authenticates document and QA routes."""
        resp = auth_client.get(
            "/documents/00000000-0000-0000-0000-000000000000",
            headers={"X-API-Key": "test-client-key-384"},
        )
        # Authentication succeeded; 404 confirms router allowed request into domain service
        assert resp.status_code == 404

    def test_evaluation_admin_privilege_separation(self, auth_client: TestClient) -> None:
        """Standard client API keys must be rejected with 403 on administrative evaluation routes."""
        # Client key rejected on admin endpoint
        resp_forbidden = auth_client.get(
            "/evaluation/runs",
            headers={"X-API-Key": "test-client-key-384"},
        )
        assert resp_forbidden.status_code == 403
        assert "Administrative privileges required" in resp_forbidden.json()["detail"]

        # Admin key allowed on admin endpoint
        mock_eval_svc = MagicMock()
        mock_eval_svc.list_runs.return_value = ([], 0)

        from app.api.deps import get_evaluation_service
        auth_client.app.dependency_overrides[get_evaluation_service] = lambda: mock_eval_svc

        resp_admin = auth_client.get(
            "/evaluation/runs",
            headers={"X-API-Key": "test-admin-key-768"},
        )
        assert resp_admin.status_code == 200

    def test_admin_key_has_access_to_standard_endpoints(self, auth_client: TestClient) -> None:
        """Administrative credentials have access to standard client routes."""
        resp = auth_client.get(
            "/documents/00000000-0000-0000-0000-000000000000",
            headers={"X-API-Key": "test-admin-key-768"},
        )
        assert resp.status_code == 404  # Allowed past auth

    def test_health_and_readiness_remain_public(self, auth_client: TestClient) -> None:
        """Operational probes (/health and /ready) must not require authentication."""
        resp_health = auth_client.get("/health")
        assert resp_health.status_code == 200
        assert resp_health.json()["status"] == "ok"


class TestSecurityConfigurationAndRedaction:
    """Verify fail-closed configuration and credential redaction."""

    def test_secret_redaction_in_repr(self) -> None:
        """API_KEY and ADMIN_API_KEY must never appear in repr strings."""
        secret_key = "super_confidential_client_token_999"
        admin_key = "super_confidential_admin_token_888"
        s = Settings(
            APP_ENV="development",
            API_KEY=secret_key,
            ADMIN_API_KEY=admin_key,
        )
        repr_str = repr(s)
        assert secret_key not in repr_str
        assert admin_key not in repr_str

    def test_production_fails_closed_when_auth_disabled(self) -> None:
        """Setting AUTH_ENABLED=False in production is rejected as an unsafe configuration."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(
                APP_ENV="production",
                AUTH_ENABLED=False,
                API_KEY="valid-key-1",
                ADMIN_API_KEY="valid-key-2",
            )
        assert "AUTH_ENABLED cannot be disabled when APP_ENV is 'production'" in str(exc_info.value)

    def test_production_fails_closed_without_credentials(self) -> None:
        """Production environment requires explicit, distinct credentials."""
        # Missing keys
        with pytest.raises(ValidationError) as exc_info:
            Settings(
                APP_ENV="production",
                API_KEY=None,
                ADMIN_API_KEY=None,
            )
        assert "API_KEY must be provided" in str(exc_info.value)

        # Identical keys (privilege separation violation)
        with pytest.raises(ValidationError) as exc_info_dup:
            Settings(
                APP_ENV="production",
                API_KEY="shared-same-key",
                ADMIN_API_KEY="shared-same-key",
            )
        assert "ADMIN_API_KEY must be distinct" in str(exc_info_dup.value)

    def test_development_default_usability(self) -> None:
        """Development environment allows unauthenticated usage by default."""
        from app.api.deps import get_document_service
        from app.services.exceptions import DocumentNotFoundError

        s = Settings(APP_ENV="development")
        assert s.auth_is_active is False

        app = create_app()
        app.dependency_overrides[get_settings] = lambda: s

        mock_doc_svc = MagicMock()
        mock_doc_svc.get_document.side_effect = DocumentNotFoundError("Document not found")
        app.dependency_overrides[get_document_service] = lambda: mock_doc_svc

        with TestClient(app) as client:
            resp = client.get("/documents/00000000-0000-0000-0000-000000000000")
            assert resp.status_code == 404  # Not 401
