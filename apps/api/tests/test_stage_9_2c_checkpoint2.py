"""Stage 9.2C Checkpoint 2 adversarial, concurrency, audit, and bootstrap security tests.

Runs isolated against `evidencedesk_test` (never touches `evidencedesk` or `evidencedesk_eval`)
and cleans up any synthetic rows created during tests without downgrading schema 0009.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import uuid

import alembic.command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import sessionmaker

from app.auth.audit import record_audit_denial, record_audit_success, sanitize_audit_details
from app.auth.bootstrap import (
    BootstrapError,
    bootstrap_initial_admin,
    verify_bootstrap_database_target,
    write_one_time_secret_file,
)
from app.auth.crypto import generate_api_key
from app.auth.permissions import GLOBAL_SUPERUSER_SCOPES, ROLE_PERMISSIONS, Scope, WorkspaceRole
from app.auth.schemas import SecurityContext
from app.core.config import Settings, get_settings
from app.db.session import reset_db_state
from app.main import app
from app.models.api_key import APIKey
from app.models.audit_log import AuditLog
from app.models.user import User
from app.models.workspace import DEFAULT_WORKSPACE_ID, Workspace, WorkspaceMember
from app.services.document import DocumentService
from app.services.exceptions import DocumentPermissionDeniedError, DocumentValidationError, InvalidQueryError
from app.services.lexical import LexicalRetrievalService
from app.services.qa import QuestionAnsweringService
from app.services.retrieval import RetrievalService
from tests.conftest import get_isolated_test_database_url


@pytest.fixture(scope="module")
def pg_test_url() -> str:
    url = get_isolated_test_database_url()
    db_name = sa.engine.make_url(url).database or ""
    assert db_name.endswith("_test"), f"Refusing non-test DB target: {db_name}"
    return url


@pytest.fixture(scope="module")
def pg_engine(pg_test_url: str):
    alembic_ini = Path(__file__).resolve().parents[3] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", pg_test_url)
    alembic.command.upgrade(cfg, "head")

    eng = sa.create_engine(pg_test_url, pool_pre_ping=True, pool_size=10, max_overflow=10)
    try:
        insp = sa.inspect(eng)
        assert insp.has_table("audit_logs"), (
            "audit_logs table missing on test DB; run alembic upgrade 0009 first."
        )
        yield eng
    finally:
        eng.dispose()


@pytest.fixture(scope="module")
def pg_runtime_test_url(pg_test_url: str, pg_engine) -> str:
    """Provision least-privilege ed_runtime_test on evidencedesk_test for APP_ENV=production tests."""
    from app.db.roles import provision_database_roles

    _res, _mig_url, run_url = provision_database_roles(
        admin_url=pg_test_url,
        migrator_role="ed_migrator_test",
        runtime_role="ed_runtime_test",
        test_only=True,
        rotate_passwords=True,
    )
    return run_url


@pytest.fixture
def isolated_env(monkeypatch: pytest.MonkeyPatch, pg_runtime_test_url: str):
    """Configure app Settings to run DB-backed auth exclusively against evidencedesk_test."""
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_MODE", "database")
    monkeypatch.setenv("ALLOW_LEGACY_STATIC_KEYS", "false")
    monkeypatch.setenv("DATABASE_URL", pg_runtime_test_url)
    monkeypatch.setenv("EXPECTED_ALEMBIC_REVISION", "0011_protect_audit_logs")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    get_settings.cache_clear()
    reset_db_state()
    yield
    get_settings.cache_clear()
    reset_db_state()


@pytest.fixture
def client(isolated_env) -> TestClient:
    with TestClient(app) as tc:
        yield tc


def _delete_test_audit_logs(db, condition) -> None:
    """Test-only cleanup helper bypassing 0011 append-only trigger as admin fixture owner."""
    db_name = (sa.engine.make_url(str(db.get_bind().url)).database or "").strip()
    if not db_name.endswith("_test"):
        raise RuntimeError(
            f"Refusing to disable audit trigger on non-test database '{db_name}'."
        )
    has_trig = bool(
        db.execute(
            sa.text("SELECT EXISTS(SELECT 1 FROM pg_trigger WHERE tgname = 'trg_audit_logs_prevent_update_delete')")
        ).scalar_one()
    )
    if has_trig:
        db.execute(sa.text("ALTER TABLE audit_logs DISABLE TRIGGER trg_audit_logs_prevent_update_delete"))
    try:
        db.execute(sa.delete(AuditLog).where(condition))
    finally:
        if has_trig:
            db.execute(sa.text("ALTER TABLE audit_logs ENABLE TRIGGER trg_audit_logs_prevent_update_delete"))


@pytest.fixture
def tenant_fixtures(pg_engine):
    """Provision isolated synthetic workspaces, users, and API keys and clean them up afterwards."""
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    created_ws_ids: list[uuid.UUID] = []
    created_user_ids: list[uuid.UUID] = []
    suffix = uuid.uuid4().hex[:8]

    def _mint_key(
        db,
        *,
        user: User,
        workspace: Workspace,
        name: str,
        scopes: list[str],
        expires_at: datetime | None = None,
        is_active: bool = True,
    ) -> tuple[APIKey, str]:
        raw_key, prefix, hashed = generate_api_key(env="test", name=name)
        key_obj = APIKey(
            id=uuid.uuid4(),
            user_id=user.id,
            workspace_id=workspace.id,
            key_prefix=prefix,
            hashed_secret=hashed,
            name=name,
            scopes=scopes,
            is_active=is_active,
            expires_at=expires_at,
        )
        db.add(key_obj)
        db.flush()
        return key_obj, raw_key

    with SessionLocal() as db:
        ws_a = Workspace(id=uuid.uuid4(), name=f"Alpha {suffix}", slug=f"alpha-{suffix}", is_active=True)
        ws_b = Workspace(id=uuid.uuid4(), name=f"Beta {suffix}", slug=f"beta-{suffix}", is_active=True)
        db.add_all([ws_a, ws_b])
        db.flush()
        created_ws_ids.extend([ws_a.id, ws_b.id])

        superuser = User(
            id=uuid.uuid4(),
            email=f"super-{suffix}@example.test",
            display_name="Global Superuser",
            is_active=True,
            is_superuser=True,
        )
        owner_a = User(
            id=uuid.uuid4(),
            email=f"owner-a-{suffix}@example.test",
            display_name="Owner Alpha",
            is_active=True,
            is_superuser=False,
        )
        admin_a = User(
            id=uuid.uuid4(),
            email=f"admin-a-{suffix}@example.test",
            display_name="Admin Alpha",
            is_active=True,
            is_superuser=False,
        )
        member_a = User(
            id=uuid.uuid4(),
            email=f"member-a-{suffix}@example.test",
            display_name="Member Alpha",
            is_active=True,
            is_superuser=False,
        )
        viewer_a = User(
            id=uuid.uuid4(),
            email=f"viewer-a-{suffix}@example.test",
            display_name="Viewer Alpha",
            is_active=True,
            is_superuser=False,
        )
        db.add_all([superuser, owner_a, admin_a, member_a, viewer_a])
        db.flush()
        created_user_ids.extend([superuser.id, owner_a.id, admin_a.id, member_a.id, viewer_a.id])

        # owner_a belongs to BOTH ws_a and ws_b to test cross-workspace key confinement
        memberships = [
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_a.id, user_id=superuser.id, role=WorkspaceRole.OWNER.value, is_active=True),
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_a.id, user_id=owner_a.id, role=WorkspaceRole.OWNER.value, is_active=True),
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_b.id, user_id=owner_a.id, role=WorkspaceRole.OWNER.value, is_active=True),
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_a.id, user_id=admin_a.id, role=WorkspaceRole.ADMIN.value, is_active=True),
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_a.id, user_id=member_a.id, role=WorkspaceRole.MEMBER.value, is_active=True),
            WorkspaceMember(id=uuid.uuid4(), workspace_id=ws_a.id, user_id=viewer_a.id, role=WorkspaceRole.VIEWER.value, is_active=True),
        ]
        db.add_all(memberships)
        db.flush()

        super_scopes = sorted(set(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]) | set(GLOBAL_SUPERUSER_SCOPES))
        super_key_obj, super_raw = _mint_key(db, user=superuser, workspace=ws_a, name="Super Key", scopes=super_scopes)
        super_narrow_obj, super_narrow_raw = _mint_key(
            db,
            user=superuser,
            workspace=ws_a,
            name="Super Narrow Read Key",
            scopes=[Scope.DOCUMENTS_READ.value, Scope.WORKSPACE_READ.value],
        )
        owner_a_obj, owner_a_raw = _mint_key(
            db,
            user=owner_a,
            workspace=ws_a,
            name="Owner A Key",
            scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]),
        )
        owner_b_obj, owner_b_raw = _mint_key(
            db,
            user=owner_a,
            workspace=ws_b,
            name="Owner B Key",
            scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]),
        )
        admin_a_obj, admin_a_raw = _mint_key(
            db,
            user=admin_a,
            workspace=ws_a,
            name="Admin A Key",
            scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.ADMIN.value]),
        )
        member_a_obj, member_a_raw = _mint_key(
            db,
            user=member_a,
            workspace=ws_a,
            name="Member A Key",
            scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.MEMBER.value]),
        )
        viewer_a_obj, viewer_a_raw = _mint_key(
            db,
            user=viewer_a,
            workspace=ws_a,
            name="Viewer A Key",
            scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.VIEWER.value]),
        )
        db.commit()

        fixture_data = {
            "suffix": suffix,
            "ws_a_id": ws_a.id,
            "ws_b_id": ws_b.id,
            "superuser_id": superuser.id,
            "owner_a_id": owner_a.id,
            "admin_a_id": admin_a.id,
            "member_a_id": member_a.id,
            "viewer_a_id": viewer_a.id,
            "super_raw": super_raw,
            "super_key_id": super_key_obj.id,
            "super_narrow_raw": super_narrow_raw,
            "owner_a_raw": owner_a_raw,
            "owner_a_key_id": owner_a_obj.id,
            "owner_b_raw": owner_b_raw,
            "admin_a_raw": admin_a_raw,
            "admin_a_key_id": admin_a_obj.id,
            "member_a_raw": member_a_raw,
            "member_a_key_id": member_a_obj.id,
            "viewer_a_raw": viewer_a_raw,
            "created_ws_ids": created_ws_ids,
            "created_user_ids": created_user_ids,
        }

    yield fixture_data

    # Thorough cleanup preserving seed/non-test data
    with SessionLocal() as db:
        ws_ids = fixture_data["created_ws_ids"]
        user_ids = fixture_data["created_user_ids"]
        if ws_ids:
            _delete_test_audit_logs(db, AuditLog.workspace_id.in_(ws_ids))
            db.execute(sa.delete(APIKey).where(APIKey.workspace_id.in_(ws_ids)))
            db.execute(sa.delete(WorkspaceMember).where(WorkspaceMember.workspace_id.in_(ws_ids)))
            db.execute(sa.delete(Workspace).where(Workspace.id.in_(ws_ids)))
        if user_ids:
            _delete_test_audit_logs(db, AuditLog.actor_user_id.in_(user_ids))
            db.execute(sa.delete(APIKey).where(APIKey.user_id.in_(user_ids)))
            db.execute(sa.delete(WorkspaceMember).where(WorkspaceMember.user_id.in_(user_ids)))
            db.execute(sa.delete(User).where(User.id.in_(user_ids)))
        db.commit()


# ----------------------------------------------------------------------
# 1. Production auth config & legacy static key deprecation
# ----------------------------------------------------------------------


def test_production_db_auth_startup_without_static_keys(pg_runtime_test_url: str) -> None:
    cfg = Settings(
        APP_ENV="production",
        AUTH_ENABLED=True,
        AUTH_MODE="database",
        ALLOW_LEGACY_STATIC_KEYS=False,
        API_KEY=None,
        ADMIN_API_KEY=None,
        DATABASE_URL=pg_runtime_test_url,
        EXPECTED_ALEMBIC_REVISION="0011_protect_audit_logs",
        _env_file=None,
    )
    assert cfg.auth_is_active is True
    assert cfg.legacy_static_auth_enabled is False

    # Production with legacy static auth explicitly enabled still fails closed without keys
    with pytest.raises(Exception):
        Settings(
            APP_ENV="production",
            AUTH_ENABLED=True,
            AUTH_MODE="auto",
            ALLOW_LEGACY_STATIC_KEYS=True,
            API_KEY=None,
            ADMIN_API_KEY=None,
            DATABASE_URL=pg_runtime_test_url,
            EXPECTED_ALEMBIC_REVISION="0011_protect_audit_logs",
            _env_file=None,
        )


def test_legacy_static_key_workspace_pivot_and_management_banned(
    monkeypatch: pytest.MonkeyPatch,
    pg_test_url: str,
    tenant_fixtures: dict,
) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_MODE", "auto")
    monkeypatch.setenv("ALLOW_LEGACY_STATIC_KEYS", "true")
    monkeypatch.setenv("API_KEY", "legacy-static-user-key-value-123456")
    monkeypatch.setenv("ADMIN_API_KEY", "legacy-static-admin-key-value-123456")
    monkeypatch.setenv("DATABASE_URL", pg_test_url)
    get_settings.cache_clear()
    reset_db_state()

    try:
        with TestClient(app) as tc:
            # Static key cannot pivot to another workspace on /documents
            r_pivot = tc.get(
                "/documents",
                headers={
                    "X-API-Key": "legacy-static-user-key-value-123456",
                    "X-Workspace-Id": str(tenant_fixtures["ws_a_id"]),
                },
            )
            assert r_pivot.status_code == 403

            # Static key (user & admin) is banned from tenant-management endpoints
            for key in ("legacy-static-user-key-value-123456", "legacy-static-admin-key-value-123456"):
                assert tc.get("/workspaces", headers={"X-API-Key": key}).status_code == 403
                assert (
                    tc.post(
                        "/admin/users",
                        headers={"X-API-Key": key},
                        json={"display_name": "Evil User"},
                    ).status_code
                    == 403
                )
    finally:
        get_settings.cache_clear()
        reset_db_state()


def test_legacy_static_key_disabled_in_production_by_default(
    monkeypatch: pytest.MonkeyPatch,
    pg_runtime_test_url: str,
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_MODE", "auto")
    monkeypatch.delenv("ALLOW_LEGACY_STATIC_KEYS", raising=False)
    monkeypatch.setenv("API_KEY", "legacy-static-user-key-value-123456")
    monkeypatch.setenv("ADMIN_API_KEY", "legacy-static-admin-key-value-123456")
    monkeypatch.setenv("DATABASE_URL", pg_runtime_test_url)
    monkeypatch.setenv("EXPECTED_ALEMBIC_REVISION", "0011_protect_audit_logs")
    get_settings.cache_clear()
    reset_db_state()
    try:
        with TestClient(app) as tc:
            resp = tc.get("/documents", headers={"X-API-Key": "legacy-static-user-key-value-123456"})
            assert resp.status_code == 401
    finally:
        get_settings.cache_clear()
        reset_db_state()


# ----------------------------------------------------------------------
# 2. Missing/Invalid credentials & Workspace isolation & Lifecycle
# ----------------------------------------------------------------------


def test_missing_and_invalid_credentials_fail_closed(client: TestClient, tenant_fixtures: dict) -> None:
    ws_a = tenant_fixtures["ws_a_id"]
    assert client.get("/workspaces").status_code == 401
    assert client.get("/workspaces", headers={"X-API-Key": "not-a-valid-key"}).status_code == 401
    assert client.get(f"/workspaces/{ws_a}/members", headers={"X-API-Key": "ed_test_deadbeef_" + "a" * 43}).status_code == 401


def test_workspace_creation_listing_cross_workspace_and_deactivation(
    client: TestClient,
    tenant_fixtures: dict,
    pg_engine,
) -> None:
    ws_a = tenant_fixtures["ws_a_id"]
    ws_b = tenant_fixtures["ws_b_id"]
    owner_a_raw = tenant_fixtures["owner_a_raw"]
    owner_b_raw = tenant_fixtures["owner_b_raw"]
    super_raw = tenant_fixtures["super_raw"]
    super_narrow_raw = tenant_fixtures["super_narrow_raw"]

    # Non-superuser OWNER cannot create workspace
    assert (
        client.post(
            "/workspaces",
            headers={"X-API-Key": owner_a_raw},
            json={"name": "Rogue", "slug": f"rogue-{tenant_fixtures['suffix']}"},
        ).status_code
        == 403
    )

    # Superuser key lacking 'workspaces:create' and 'system:admin' cannot bypass via is_superuser
    assert (
        client.post(
            "/workspaces",
            headers={"X-API-Key": super_narrow_raw},
            json={"name": "Narrow", "slug": f"narrow-{tenant_fixtures['suffix']}"},
        ).status_code
        == 403
    )
    assert client.get(f"/workspaces/{ws_b}", headers={"X-API-Key": super_narrow_raw}).status_code == 404

    # Superuser with full scopes creates workspace C atomically with OWNER membership
    slug_c = f"gamma-{tenant_fixtures['suffix']}"
    r_create = client.post(
        "/workspaces",
        headers={"X-API-Key": super_raw},
        json={"name": "Gamma Workspace", "slug": slug_c},
    )
    assert r_create.status_code == 201
    ws_c_id = uuid.UUID(r_create.json()["id"])
    tenant_fixtures["created_ws_ids"].append(ws_c_id)

    # Duplicate slug -> 409
    assert (
        client.post(
            "/workspaces",
            headers={"X-API-Key": super_raw},
            json={"name": "Gamma Duplicate", "slug": slug_c},
        ).status_code
        == 409
    )

    # Ordinary owner_a belongs to both ws_a and ws_b, but key bound to ws_a only sees ws_a!
    r_list = client.get("/workspaces", headers={"X-API-Key": owner_a_raw})
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 1
    assert r_list.json()["items"][0]["id"] == str(ws_a)

    # Cross-workspace access with ws_a key toward ws_b -> 404 (no info leak) and 403 on X-Workspace-Id pivot
    assert client.get(f"/workspaces/{ws_b}", headers={"X-API-Key": owner_a_raw}).status_code == 404
    assert client.get(f"/workspaces/{ws_b}/members", headers={"X-API-Key": owner_a_raw}).status_code == 404
    assert client.get(f"/workspaces/{ws_b}/api-keys", headers={"X-API-Key": owner_a_raw}).status_code == 404
    assert client.get(f"/workspaces/{ws_b}/audit-logs", headers={"X-API-Key": owner_a_raw}).status_code == 404
    assert (
        client.get(
            f"/workspaces/{ws_a}",
            headers={"X-API-Key": owner_a_raw, "X-Workspace-Id": str(ws_b)},
        ).status_code
        == 403
    )

    # Deactivate ws_b using owner_b_raw -> invalidates owner_b_raw on subsequent requests!
    r_deact = client.patch(
        f"/workspaces/{ws_b}",
        headers={"X-API-Key": owner_b_raw},
        json={"is_active": False},
    )
    assert r_deact.status_code == 200
    assert r_deact.json()["is_active"] is False
    assert client.get(f"/workspaces/{ws_b}", headers={"X-API-Key": owner_b_raw}).status_code == 401

    # Global superuser from ws_a reactivates ws_b -> owner_b_raw works again
    r_react = client.patch(
        f"/workspaces/{ws_b}",
        headers={"X-API-Key": super_raw},
        json={"is_active": True},
    )
    assert r_react.status_code == 200
    assert r_react.json()["is_active"] is True
    assert client.get(f"/workspaces/{ws_b}", headers={"X-API-Key": owner_b_raw}).status_code == 200


# ----------------------------------------------------------------------
# 3. Membership management, hierarchy & concurrent last-owner protection
# ----------------------------------------------------------------------


def test_role_hierarchy_and_membership_revocation(
    client: TestClient,
    tenant_fixtures: dict,
) -> None:
    ws_a = tenant_fixtures["ws_a_id"]
    suffix = tenant_fixtures["suffix"]
    super_raw = tenant_fixtures["super_raw"]
    owner_a_raw = tenant_fixtures["owner_a_raw"]
    admin_a_raw = tenant_fixtures["admin_a_raw"]
    member_a_raw = tenant_fixtures["member_a_raw"]

    # Non-superuser cannot provision global users
    assert (
        client.post(
            "/admin/users",
            headers={"X-API-Key": owner_a_raw},
            json={"email": f"u1-{suffix}@example.test", "display_name": "U1"},
        ).status_code
        == 403
    )

    # Superuser provisions two regular users (never superuser)
    r_u1 = client.post(
        "/admin/users",
        headers={"X-API-Key": super_raw},
        json={"email": f"u1-{suffix}@example.test", "display_name": "User One"},
    )
    assert r_u1.status_code == 201
    u1_id = uuid.UUID(r_u1.json()["id"])
    assert r_u1.json()["is_superuser"] is False
    tenant_fixtures["created_user_ids"].append(u1_id)

    # Duplicate email -> 409
    assert (
        client.post(
            "/admin/users",
            headers={"X-API-Key": super_raw},
            json={"email": f"u1-{suffix}@example.test", "display_name": "User Dup"},
        ).status_code
        == 409
    )

    # ADMIN cannot add user as OWNER or ADMIN, and cannot modify OWNER or superuser
    assert (
        client.post(
            f"/workspaces/{ws_a}/members",
            headers={"X-API-Key": admin_a_raw},
            json={"user_id": str(u1_id), "role": "owner"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/workspaces/{ws_a}/members",
            headers={"X-API-Key": admin_a_raw},
            json={"user_id": str(u1_id), "role": "admin"},
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/workspaces/{ws_a}/members/{tenant_fixtures['owner_a_id']}",
            headers={"X-API-Key": admin_a_raw},
            json={"role": "member"},
        ).status_code
        == 403
    )
    # Ordinary OWNER cannot modify global superuser membership
    assert (
        client.patch(
            f"/workspaces/{ws_a}/members/{tenant_fixtures['superuser_id']}",
            headers={"X-API-Key": owner_a_raw},
            json={"role": "viewer"},
        ).status_code
        == 403
    )

    # ADMIN adds u1 as MEMBER and issues a narrow key for u1 -> succeeds
    assert (
        client.post(
            f"/workspaces/{ws_a}/members",
            headers={"X-API-Key": admin_a_raw},
            json={"user_id": str(u1_id), "role": "member"},
        ).status_code
        == 201
    )

    # Soft revoke member_a -> revokes member_a's API key permanently
    r_rev = client.delete(
        f"/workspaces/{ws_a}/members/{tenant_fixtures['member_a_id']}",
        headers={"X-API-Key": owner_a_raw},
    )
    assert r_rev.status_code == 200
    assert r_rev.json()["is_active"] is False
    assert client.get("/documents", headers={"X-API-Key": member_a_raw}).status_code == 401

    # Reactivating member_a does NOT resurrect their old revoked API key
    r_re = client.patch(
        f"/workspaces/{ws_a}/members/{tenant_fixtures['member_a_id']}",
        headers={"X-API-Key": owner_a_raw},
        json={"is_active": True},
    )
    assert r_re.status_code == 200
    assert r_re.json()["is_active"] is True
    assert client.get("/documents", headers={"X-API-Key": member_a_raw}).status_code == 401


def test_concurrent_last_owner_removal_postgresql(
    pg_engine,
    tenant_fixtures: dict,
    isolated_env,
) -> None:
    """Two concurrent transactions trying to remove the last two owners cannot leave 0 active owners."""
    ws_a = tenant_fixtures["ws_a_id"]
    super_raw = tenant_fixtures["super_raw"]
    owner_a_id = tenant_fixtures["owner_a_id"]
    super_id = tenant_fixtures["superuser_id"]

    # ws_a currently has two active owners: superuser and owner_a.
    # Race two concurrent requests with super_raw trying to demote/revoke superuser and owner_a simultaneously.
    # Because of Workspace FOR UPDATE serialization, strictly ONE succeeds (200) and ONE is blocked (409 last owner).
    def _demote(target_uid: uuid.UUID) -> int:
        with TestClient(app) as local_client:
            resp = local_client.patch(
                f"/workspaces/{ws_a}/members/{target_uid}",
                headers={"X-API-Key": super_raw},
                json={"role": "member"},
            )
            return resp.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_demote, owner_a_id)
        f2 = pool.submit(_demote, super_id)
        codes = sorted([f1.result(), f2.result()])

    assert codes == [200, 409]

    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    with SessionLocal() as db:
        active_owners = db.execute(
            sa.select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == ws_a,
                WorkspaceMember.role == WorkspaceRole.OWNER.value,
                WorkspaceMember.is_active.is_(True),
            )
        ).scalars().all()
        assert len(active_owners) == 1


# ----------------------------------------------------------------------
# 4. API-key lifecycle, escalation blocks, Cache-Control, concurrency
# ----------------------------------------------------------------------


def test_api_key_escalation_expiration_and_rotation_guards(
    client: TestClient,
    tenant_fixtures: dict,
    pg_engine,
) -> None:
    ws_a = tenant_fixtures["ws_a_id"]
    owner_a_raw = tenant_fixtures["owner_a_raw"]
    admin_a_raw = tenant_fixtures["admin_a_raw"]
    member_a_raw = tenant_fixtures["member_a_raw"]

    # Member cannot mint keys at all -> 403
    assert (
        client.post(
            f"/workspaces/{ws_a}/api-keys",
            headers={"X-API-Key": member_a_raw},
            json={"name": "Nope", "scopes": ["documents:read"]},
        ).status_code
        == 403
    )

    # Admin cannot escalate scopes above caller/target role or mint keys for Owner
    assert (
        client.post(
            f"/workspaces/{ws_a}/api-keys",
            headers={"X-API-Key": admin_a_raw},
            json={
                "name": "Escalate",
                "user_id": str(tenant_fixtures["viewer_a_id"]),
                "scopes": ["documents:write"],
            },
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/workspaces/{ws_a}/api-keys",
            headers={"X-API-Key": admin_a_raw},
            json={
                "name": "ForOwner",
                "user_id": str(tenant_fixtures["owner_a_id"]),
                "scopes": ["documents:read"],
            },
        ).status_code
        == 403
    )
    assert (
        client.delete(
            f"/workspaces/{ws_a}/api-keys/{tenant_fixtures['owner_a_key_id']}",
            headers={"X-API-Key": admin_a_raw},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/workspaces/{ws_a}/api-keys/{tenant_fixtures['owner_a_key_id']}/rotate",
            headers={"X-API-Key": admin_a_raw},
            json={},
        ).status_code
        == 403
    )

    # Valid key creation returns Cache-Control: no-store and hides secrets in list
    exp_future = (datetime.now(timezone.utc) + timedelta(days=10)).isoformat()
    r_create = client.post(
        f"/workspaces/{ws_a}/api-keys",
        headers={"X-API-Key": owner_a_raw},
        json={
            "name": "Scoped Worker Key",
            "user_id": str(tenant_fixtures["member_a_id"]),
            "scopes": ["documents:read"],
            "expires_at": exp_future,
        },
    )
    assert r_create.status_code == 201
    assert r_create.headers.get("Cache-Control") == "no-store"
    created = r_create.json()
    new_key_id = created["id"]

    # Naive datetime & excessive TTL rejected
    assert (
        client.post(
            f"/workspaces/{ws_a}/api-keys",
            headers={"X-API-Key": owner_a_raw},
            json={"name": "Naive", "scopes": ["documents:read"], "expires_at": "2030-01-01T00:00:00"},
        ).status_code
        == 400
    )

    # List keys never reveals hashed_secret or raw key
    r_list = client.get(f"/workspaces/{ws_a}/api-keys", headers={"X-API-Key": owner_a_raw})
    assert r_list.status_code == 200
    body_text = json.dumps(r_list.json())
    assert created["key"] not in body_text
    assert "hashed_secret" not in body_text

    # Cannot extend expiration on rotation
    farther_future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
    assert (
        client.post(
            f"/workspaces/{ws_a}/api-keys/{new_key_id}/rotate",
            headers={"X-API-Key": owner_a_raw},
            json={"expires_at": farther_future},
        ).status_code
        == 400
    )

    # Excessive grace period rejected
    assert (
        client.post(
            f"/workspaces/{ws_a}/api-keys/{new_key_id}/rotate",
            headers={"X-API-Key": owner_a_raw},
            json={"grace_period_seconds": 999999},
        ).status_code
        == 400
    )

    # Zero-grace rotation succeeds, returns Cache-Control: no-store, invalidates old key immediately
    r_rot = client.post(
        f"/workspaces/{ws_a}/api-keys/{new_key_id}/rotate",
        headers={"X-API-Key": owner_a_raw},
        json={"grace_period_seconds": 0},
    )
    assert r_rot.status_code == 200
    assert r_rot.headers.get("Cache-Control") == "no-store"
    assert client.get("/documents", headers={"X-API-Key": created["key"]}).status_code == 401
    assert client.get("/documents", headers={"X-API-Key": r_rot.json()["key"]}).status_code == 200

    # Re-rotating revoked/replaced key -> 409
    assert (
        client.post(
            f"/workspaces/{ws_a}/api-keys/{new_key_id}/rotate",
            headers={"X-API-Key": owner_a_raw},
            json={},
        ).status_code
        == 409
    )

    # Expired key rotation rejected -> 409
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    with SessionLocal() as db:
        _, p_exp, h_exp = generate_api_key(env="test", name="Expired Key")
        exp_key = APIKey(
            id=uuid.uuid4(),
            user_id=tenant_fixtures["member_a_id"],
            workspace_id=ws_a,
            key_prefix=p_exp,
            hashed_secret=h_exp,
            name="Expired Key",
            scopes=["documents:read"],
            is_active=True,
            expires_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        db.add(exp_key)
        db.commit()
        exp_id = exp_key.id

    assert (
        client.post(
            f"/workspaces/{ws_a}/api-keys/{exp_id}/rotate",
            headers={"X-API-Key": owner_a_raw},
            json={},
        ).status_code
        == 409
    )


def test_concurrent_api_key_rotation_allows_single_successor(
    pg_engine,
    tenant_fixtures: dict,
    isolated_env,
) -> None:
    ws_a = tenant_fixtures["ws_a_id"]
    owner_a_raw = tenant_fixtures["owner_a_raw"]
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)

    with SessionLocal() as db:
        _, pref, hsec = generate_api_key(env="test", name="Race Target")
        target = APIKey(
            id=uuid.uuid4(),
            user_id=tenant_fixtures["member_a_id"],
            workspace_id=ws_a,
            key_prefix=pref,
            hashed_secret=hsec,
            name="Race Target",
            scopes=["documents:read"],
            is_active=True,
        )
        db.add(target)
        db.commit()
        target_id = target.id

    def _rotate() -> int:
        with TestClient(app) as tc:
            resp = tc.post(
                f"/workspaces/{ws_a}/api-keys/{target_id}/rotate",
                headers={"X-API-Key": owner_a_raw},
                json={"grace_period_seconds": 300},
            )
            return resp.status_code

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = sorted(f.result() for f in [pool.submit(_rotate) for _ in range(3)])

    assert results == [200, 409, 409]


# ----------------------------------------------------------------------
# 5. Audit logging: secret scrubbing, rollback semantics, read-only endpoints
# ----------------------------------------------------------------------


def test_audit_secret_scrubbing_and_transaction_rollback(
    pg_engine,
    tenant_fixtures: dict,
    client: TestClient,
) -> None:
    ws_a = tenant_fixtures["ws_a_id"]
    owner_a_raw = tenant_fixtures["owner_a_raw"]

    scrubbed = sanitize_audit_details({
        "name": "Bearer supersecretvalue123456 ed_test_a1b2c3d4_secretvalue12345678901234567890",
        "key_prefix": "ed_test_12345678",
        "reason": {"nested_secret": "do-not-leak"},
        "scopes": ["documents:read", {"api_key": "nested-leak"}],
        "api_key": "SECRET",
        "password": "SECRET",
        "authorization": "Bearer SECRET",
        "hashed_secret": "SECRET",
        "email": "private@example.com",
        "unknown_field": "dropped",
    })
    assert "nested_secret" not in str(scrubbed)
    assert "nested-leak" not in str(scrubbed)
    assert "secretvalue1234567890" not in str(scrubbed)
    assert "supersecretvalue123456" not in str(scrubbed)
    assert scrubbed["key_prefix"] == "ed_test_12345678"
    assert scrubbed["scopes"] == ["documents:read"]

    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    marker_id = f"rollback-check-{uuid.uuid4().hex[:8]}"
    with SessionLocal() as db:
        record_audit_success(
            db,
            workspace_id=ws_a,
            actor_user_id=tenant_fixtures["owner_a_id"],
            actor_api_key_id=tenant_fixtures["owner_a_key_id"],
            action="test.rollback_success",
            target_type="api_key",
            target_id=marker_id,
        )
        # Denial uses isolated session so rollback below keeps ONLY the denial record!
        record_audit_denial(
            db,
            workspace_id=ws_a,
            actor_user_id=tenant_fixtures["owner_a_id"],
            actor_api_key_id=tenant_fixtures["owner_a_key_id"],
            action="test.rollback_denial",
            target_type="api_key",
            target_id=marker_id,
            details={"reason": "simulated_rollback"},
        )
        db.rollback()

    r_logs = client.get(f"/workspaces/{ws_a}/audit-logs", headers={"X-API-Key": owner_a_raw})
    assert r_logs.status_code == 200
    items = r_logs.json()["items"]
    matching = [item for item in items if item["target_id"] == marker_id]
    assert len(matching) == 1
    assert matching[0]["action"] == "test.rollback_denial"
    assert matching[0]["outcome"] == "denied"

    # Append-only: no PUT/PATCH/DELETE endpoint for audit logs
    assert client.delete(f"/workspaces/{ws_a}/audit-logs", headers={"X-API-Key": owner_a_raw}).status_code in (404, 405)


# ----------------------------------------------------------------------
# 6. Secure local admin bootstrap CLI (isolated to evidencedesk_test)
# ----------------------------------------------------------------------


def test_secure_admin_bootstrap_isolated_to_test_db(
    pg_engine,
    pg_test_url: str,
    tmp_path: Path,
) -> None:
    # Target verification refuses evidencedesk_eval and mismatches
    with pytest.raises(BootstrapError):
        verify_bootstrap_database_target("postgresql+psycopg://u:p@127.0.0.1:5433/evidencedesk_eval")
    with pytest.raises(BootstrapError):
        verify_bootstrap_database_target(pg_test_url, expected_db="evidencedesk")
    assert verify_bootstrap_database_target(pg_test_url, expected_db="evidencedesk_test") == "evidencedesk_test"

    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    suffix = uuid.uuid4().hex[:8]
    boot_email = f"boot-{suffix}@example.test"
    non_super_email = f"regular-{suffix}@example.test"
    ws_slug = f"boot-ws-{suffix}"
    ws_id_to_clean: uuid.UUID | None = None
    user_ids_to_clean: list[uuid.UUID] = []

    try:
        with SessionLocal() as db:
            # Must refuse to promote an existing non-superuser by email match
            regular = User(
                id=uuid.uuid4(),
                email=non_super_email,
                display_name="Regular User",
                is_active=True,
                is_superuser=False,
            )
            db.add(regular)
            db.commit()
            user_ids_to_clean.append(regular.id)

            with pytest.raises(BootstrapError):
                bootstrap_initial_admin(
                    db,
                    database_name="evidencedesk_test",
                    email=non_super_email,
                    workspace_slug=ws_slug,
                )

            # First bootstrap succeeds idempotently
            res1 = bootstrap_initial_admin(
                db,
                database_name="evidencedesk_test",
                email=boot_email,
                workspace_slug=ws_slug,
                app_env="production",
            )
            assert res1.status == "provisioned"
            assert res1.raw_api_key is not None
            ws_id_to_clean = res1.workspace_id
            user_ids_to_clean.append(res1.user_id)

            # Second bootstrap without --rotate is idempotent and returns NO plaintext secret
            res2 = bootstrap_initial_admin(
                db,
                database_name="evidencedesk_test",
                email=boot_email,
                workspace_slug=ws_slug,
                app_env="production",
            )
            assert res2.status == "already_provisioned"
            assert res2.raw_api_key is None
            assert res2.api_key_id == res1.api_key_id

            # Explicit rotate=True issues new key and revokes old one
            res3 = bootstrap_initial_admin(
                db,
                database_name="evidencedesk_test",
                email=boot_email,
                workspace_slug=ws_slug,
                rotate=True,
                app_env="production",
            )
            assert res3.status == "rotated"
            assert res3.raw_api_key is not None
            assert res3.api_key_id != res1.api_key_id

            secret_out = tmp_path / "boot_secret.json"
            write_one_time_secret_file(secret_out, res3)
            assert secret_out.exists()
            parsed_secret = json.loads(secret_out.read_text(encoding="utf-8"))
            assert parsed_secret["api_key"] == res3.raw_api_key
            if os.name != "nt":
                assert (secret_out.stat().st_mode & 0o777) == 0o600

        # Concurrent PostgreSQL bootstrap runs cannot create duplicate privileged credentials
        conc_slug = f"boot-conc-{suffix}"
        conc_email = f"boot-conc-{suffix}@example.test"

        def _concurrent_boot():
            with SessionLocal() as local_db:
                return bootstrap_initial_admin(
                    local_db,
                    database_name="evidencedesk_test",
                    email=conc_email,
                    workspace_slug=conc_slug,
                    app_env="production",
                )

        with ThreadPoolExecutor(max_workers=3) as pool:
            conc_results = [f.result() for f in [pool.submit(_concurrent_boot) for _ in range(3)]]
        assert sorted(r.status for r in conc_results) == [
            "already_provisioned",
            "already_provisioned",
            "provisioned",
        ]
        conc_ws_id = conc_results[0].workspace_id
        conc_uid = conc_results[0].user_id
        with SessionLocal() as db:
            keys = db.execute(sa.select(APIKey).where(APIKey.workspace_id == conc_ws_id)).scalars().all()
            assert len(keys) == 1
            _delete_test_audit_logs(db, AuditLog.workspace_id == conc_ws_id)
            db.execute(sa.delete(APIKey).where(APIKey.workspace_id == conc_ws_id))
            db.execute(sa.delete(WorkspaceMember).where(WorkspaceMember.workspace_id == conc_ws_id))
            db.execute(sa.delete(Workspace).where(Workspace.id == conc_ws_id))
            db.execute(sa.delete(User).where(User.id == conc_uid))
            db.commit()
    finally:
        with SessionLocal() as db:
            if ws_id_to_clean is not None:
                _delete_test_audit_logs(db, AuditLog.workspace_id == ws_id_to_clean)
                db.execute(sa.delete(APIKey).where(APIKey.workspace_id == ws_id_to_clean))
                db.execute(sa.delete(WorkspaceMember).where(WorkspaceMember.workspace_id == ws_id_to_clean))
                db.execute(sa.delete(Workspace).where(Workspace.id == ws_id_to_clean))
            if user_ids_to_clean:
                db.execute(sa.delete(User).where(User.id.in_(user_ids_to_clean)))
            db.commit()


# ----------------------------------------------------------------------
# 7. Fail-closed service guards (Phase 1 audit checks)
# ----------------------------------------------------------------------


def test_services_fail_closed_on_missing_or_conflicting_workspace_context(
    pg_engine,
    pg_test_url: str,
) -> None:
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)
    settings = Settings(APP_ENV="test", AUTH_ENABLED=True, AUTH_MODE="database", DATABASE_URL=pg_test_url)
    with SessionLocal() as db:
        doc_svc = DocumentService(db=db, settings=settings)
        with pytest.raises(DocumentValidationError):
            doc_svc.get_document(uuid.uuid4(), workspace_id=None)
        with pytest.raises(DocumentValidationError):
            doc_svc.delete_document(uuid.uuid4(), workspace_id=None)

        ctx = SecurityContext(
            workspace_id=DEFAULT_WORKSPACE_ID,
            user_id=uuid.uuid4(),
            role=WorkspaceRole.OWNER.value,
            effective_scopes=sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]),
        )
        with pytest.raises(DocumentPermissionDeniedError):
            doc_svc.delete_document(uuid.uuid4(), ctx=ctx, workspace_id=uuid.uuid4())

        lex_svc = LexicalRetrievalService(db=db, settings=settings)
        with pytest.raises(ValueError):
            lex_svc.retrieve("test query", workspace_id=None)

        ret_svc = RetrievalService(db=db, lexical_service=lex_svc, settings=settings)
        with pytest.raises(ValueError):
            ret_svc.retrieve("test query", workspace_id=None)

        qa_svc = QuestionAnsweringService(retrieval_service=ret_svc, settings=settings)
        with pytest.raises(InvalidQueryError):
            qa_svc.answer_question("test query", workspace_id=None)


def test_phase1_preflight_patch_revocation_role_promotion_grace_cap_and_narrow_superuser(
    client: TestClient,
    tenant_fixtures: dict,
    pg_engine,
) -> None:
    ws_a = tenant_fixtures["ws_a_id"]
    owner_a_raw = tenant_fixtures["owner_a_raw"]
    viewer_id = tenant_fixtures["viewer_a_id"]
    viewer_raw = tenant_fixtures["viewer_a_raw"]
    SessionLocal = sessionmaker(bind=pg_engine, autocommit=False, autoflush=False)

    # 1. Role promotion (VIEWER -> OWNER) does NOT expand previously issued narrow key scopes
    assert (
        client.patch(
            f"/workspaces/{ws_a}/members/{viewer_id}",
            headers={"X-API-Key": owner_a_raw},
            json={"role": "owner"},
        ).status_code
        == 200
    )
    assert client.get(f"/workspaces/{ws_a}/audit-logs", headers={"X-API-Key": viewer_raw}).status_code == 403

    # 2. PATCH is_active=False revokes existing credentials; reactivation does not resurrect them
    assert (
        client.patch(
            f"/workspaces/{ws_a}/members/{viewer_id}",
            headers={"X-API-Key": owner_a_raw},
            json={"is_active": False},
        ).status_code
        == 200
    )
    assert client.get("/documents", headers={"X-API-Key": viewer_raw}).status_code == 401
    assert (
        client.patch(
            f"/workspaces/{ws_a}/members/{viewer_id}",
            headers={"X-API-Key": owner_a_raw},
            json={"is_active": True},
        ).status_code
        == 200
    )
    assert client.get("/documents", headers={"X-API-Key": viewer_raw}).status_code == 401

    # 3. Narrow superuser key with system:admin ONLY cannot bypass missing 'workspaces:create'
    with SessionLocal() as db:
        raw_sys_only, pref, hsec = generate_api_key(env="test", name="SysAdminNoCreate")
        sys_only = APIKey(
            id=uuid.uuid4(),
            user_id=tenant_fixtures["superuser_id"],
            workspace_id=ws_a,
            key_prefix=pref,
            hashed_secret=hsec,
            name="SysAdminNoCreate",
            scopes=[Scope.SYSTEM_ADMIN.value, Scope.WORKSPACE_READ.value],
            is_active=True,
        )
        db.add(sys_only)
        db.commit()

    assert (
        client.post(
            "/workspaces",
            headers={"X-API-Key": raw_sys_only},
            json={"name": "Bypass", "slug": f"bypass-{tenant_fixtures['suffix']}"},
        ).status_code
        == 403
    )

    # 4. Rotation grace period cannot extend original key expiration lifetime
    short_exp = datetime.now(timezone.utc) + timedelta(seconds=30)
    r_short = client.post(
        f"/workspaces/{ws_a}/api-keys",
        headers={"X-API-Key": owner_a_raw},
        json={
            "name": "Short TTL",
            "user_id": str(tenant_fixtures["member_a_id"]),
            "scopes": ["documents:read"],
            "expires_at": short_exp.isoformat(),
        },
    )
    assert r_short.status_code == 201
    short_id = uuid.UUID(r_short.json()["id"])

    r_rot = client.post(
        f"/workspaces/{ws_a}/api-keys/{short_id}/rotate",
        headers={"X-API-Key": owner_a_raw},
        json={"grace_period_seconds": 300},
    )
    assert r_rot.status_code == 200
    with SessionLocal() as db:
        old_row = db.execute(sa.select(APIKey).where(APIKey.id == short_id)).scalar_one()
        assert old_row.expires_at is not None
        assert old_row.expires_at <= short_exp + timedelta(seconds=1)
