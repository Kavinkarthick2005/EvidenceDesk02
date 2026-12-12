"""Stage 9.3C Database Privilege Separation and SQL-Level Audit Protection Tests.

Provisions isolated test-only PostgreSQL roles (`ed_migrator_test`, `ed_runtime_test`)
scoped strictly to `evidencedesk_test`, applies migration `0011_protect_audit_logs`,
executes real PostgreSQL adversarial privilege denial tests as `ed_runtime_test`, and
runs full end-to-end FastAPI/worker/bootstrap integration strictly under `ed_runtime_test`.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import uuid

import alembic.command
from alembic.config import Config
from fastapi.testclient import TestClient
import psycopg
import pytest
import sqlalchemy as sa
from sqlalchemy.exc import DBAPIError, IntegrityError, ProgrammingError
from sqlalchemy.orm import Session, sessionmaker

from app.auth.bootstrap import bootstrap_initial_admin
from app.auth.permissions import ROLE_PERMISSIONS, WorkspaceRole
from app.core.config import Settings, get_settings
from app.db.roles import RoleProvisioningError, provision_database_roles
from app.db.session import get_engine, reset_db_state
from app.main import create_app
from app.models.audit_log import AuditLog
from app.models.document import Document
from app.models.evaluation import EvaluationResult, EvaluationRun
from app.models.user import DEFAULT_SYSTEM_USER_ID, User
from app.models.workspace import DEFAULT_WORKSPACE_ID
from tests.conftest import get_isolated_test_database_url

ALEMBIC_INI_PATH = Path(__file__).resolve().parents[3] / "alembic.ini"


@pytest.fixture(scope="module")
def admin_test_url() -> str:
    url = get_isolated_test_database_url()
    db_name = sa.engine.make_url(url).database or ""
    assert db_name.endswith("_test"), f"Refusing non-test DB: {db_name}"
    return url


@pytest.fixture(scope="module")
def role_urls(admin_test_url: str, tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """Ensure `evidencedesk_test` is at head (0011) and provision isolated test roles."""
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("sqlalchemy.url", admin_test_url)
    alembic.command.upgrade(cfg, "head")

    cred_dir = tmp_path_factory.mktemp("role_creds")
    cred_file = cred_dir / "test_roles.json"
    res, mig_url, run_url = provision_database_roles(
        admin_url=admin_test_url,
        migrator_role="ed_migrator_test",
        runtime_role="ed_runtime_test",
        test_only=True,
        rotate_passwords=True,
        output_file=cred_file,
    )
    assert res.database_name.endswith("_test")
    assert cred_file.exists()
    data = json.loads(cred_file.read_text(encoding="utf-8"))
    assert "MIGRATION_DATABASE_URL" in data and "DATABASE_URL" in data
    try:
        yield mig_url, run_url
    finally:
        _clean_test_data(admin_test_url)


def _clean_test_data(admin_url: str) -> None:
    eng = sa.create_engine(admin_url)
    try:
        with Session(eng) as s:
            s.execute(sa.text("DELETE FROM evaluation_results"))
            s.execute(sa.text("DELETE FROM evaluation_runs"))
            s.execute(sa.text("DELETE FROM ingestion_jobs"))
            s.execute(sa.text("DELETE FROM chunk_embeddings"))
            s.execute(sa.text("DELETE FROM chunks"))
            s.execute(sa.text("DELETE FROM documents"))
            # Bypass audit_logs append-only trigger only as admin cleanup helper? No: never delete audit_logs in runtime!
            # Clean test-created audit rows only via session-local disable as table owner in isolated test DB.
            s.execute(sa.text("ALTER TABLE audit_logs DISABLE TRIGGER trg_audit_logs_prevent_update_delete"))
            s.execute(sa.text("DELETE FROM audit_logs"))
            s.execute(sa.text("ALTER TABLE audit_logs ENABLE TRIGGER trg_audit_logs_prevent_update_delete"))
            s.execute(sa.text("DELETE FROM api_keys"))
            s.execute(sa.text("DELETE FROM workspace_memberships WHERE workspace_id != :dw"), {"dw": DEFAULT_WORKSPACE_ID})
            s.execute(sa.text("DELETE FROM workspaces WHERE id != :dw"), {"dw": DEFAULT_WORKSPACE_ID})
            s.execute(sa.text("DELETE FROM users WHERE id != :su"), {"su": DEFAULT_SYSTEM_USER_ID})
            s.commit()
    finally:
        eng.dispose()


# ----------------------------------------------------------------------
# 1. Role Provisioning & Connection Separation Safety
# ----------------------------------------------------------------------


def test_role_provisioning_safety_guards_and_config_separation(admin_test_url: str) -> None:
    """Verify test-only provisioning refuses dev/eval DBs and production config rejects unsafe fallback."""
    dev_url = sa.engine.make_url(admin_test_url).set(database="evidencedesk").render_as_string(hide_password=False)
    eval_url = sa.engine.make_url(admin_test_url).set(database="evidencedesk_eval").render_as_string(hide_password=False)

    with pytest.raises(RoleProvisioningError, match="\\*_test"):
        provision_database_roles(admin_url=dev_url, test_only=True)

    with pytest.raises(RoleProvisioningError, match="evidencedesk_eval"):
        provision_database_roles(admin_url=eval_url, test_only=False)

    with pytest.raises(RoleProvisioningError, match="_test"):
        provision_database_roles(
            admin_url=admin_test_url,
            migrator_role="ed_migrator",
            runtime_role="ed_runtime",
            test_only=True,
        )

    # Production config rejects missing MIGRATION_DATABASE_URL, missing EXPECTED_ALEMBIC_REVISION,
    # administrative runtime roles, and shared-role credentials
    prod_missing_mig = Settings(
        APP_ENV="production",
        AUTH_MODE="database",
        DATABASE_URL="postgresql+psycopg://ed_runtime:secret_pw_1@127.0.0.1:5433/evidencedesk",
        EXPECTED_ALEMBIC_REVISION="0011_protect_audit_logs",
        _env_file=None,
    )
    with pytest.raises(ValueError, match="MIGRATION_DATABASE_URL"):
        _ = prod_missing_mig.resolved_migration_database_url

    with pytest.raises(ValueError, match="administrative role"):
        Settings(
            APP_ENV="production",
            AUTH_MODE="database",
            DATABASE_URL="postgresql+psycopg://evidencedesk:secret_pw_1@127.0.0.1:5433/evidencedesk",
            MIGRATION_DATABASE_URL="postgresql+psycopg://ed_migrator:secret_pw_2@127.0.0.1:5433/evidencedesk",
            EXPECTED_ALEMBIC_REVISION="0011_protect_audit_logs",
            _env_file=None,
        )

    with pytest.raises(ValueError, match="EXPECTED_ALEMBIC_REVISION"):
        Settings(
            APP_ENV="production",
            AUTH_MODE="database",
            DATABASE_URL="postgresql+psycopg://ed_runtime:secret_pw_1@127.0.0.1:5433/evidencedesk",
            MIGRATION_DATABASE_URL="postgresql+psycopg://ed_migrator:secret_pw_2@127.0.0.1:5433/evidencedesk",
            _env_file=None,
        )

    with pytest.raises(ValueError, match="distinct PostgreSQL roles"):
        Settings(
            APP_ENV="production",
            AUTH_MODE="database",
            DATABASE_URL="postgresql+psycopg://same_role:secret_pw_1@127.0.0.1:5433/evidencedesk",
            MIGRATION_DATABASE_URL="postgresql+psycopg://same_role:secret_pw_2@127.0.0.1:5433/evidencedesk",
            EXPECTED_ALEMBIC_REVISION="0011_protect_audit_logs",
            _env_file=None,
        )

    valid_prod = Settings(
        APP_ENV="production",
        AUTH_MODE="database",
        DATABASE_URL="postgresql+psycopg://ed_runtime:super_secret_runtime@127.0.0.1:5433/evidencedesk",
        MIGRATION_DATABASE_URL="postgresql+psycopg://ed_migrator:super_secret_mig@127.0.0.1:5433/evidencedesk",
        EXPECTED_ALEMBIC_REVISION="0011_protect_audit_logs",
        _env_file=None,
    )
    assert "super_secret_runtime" not in valid_prod.safe_database_url
    assert "super_secret_mig" not in valid_prod.safe_migration_database_url


def test_provisioning_failure_cleanup_idempotency_and_worker_revision_gate(
    admin_test_url: str,
    role_urls: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify provisioning refuses current admin role, rolls back new roles on write error, and worker checks revision."""
    import asyncio
    from app.services.ingestion_worker import IngestionWorkerManager

    # Refuse modifying current admin role
    with pytest.raises(RoleProvisioningError, match="current administrative connection role"):
        provision_database_roles(
            admin_url=admin_test_url,
            migrator_role="evidencedesk",
            runtime_role="ed_runtime_test",
            test_only=False,
        )

    # Idempotent re-run on existing test roles without rotating passwords
    res_idem, _, _ = provision_database_roles(
        admin_url=admin_test_url,
        migrator_role="ed_migrator_test",
        runtime_role="ed_runtime_test",
        test_only=True,
        rotate_passwords=False,
    )
    assert res_idem.migrator_created is False and res_idem.runtime_created is False

    # Simulated credential file write failure cleans up newly created temporary roles
    from app.db import roles as roles_mod

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(roles_mod, "_write_credentials_file", _boom)
    tmp_mig = f"tmp_mig_{uuid.uuid4().hex[:6]}_test"
    tmp_run = f"tmp_run_{uuid.uuid4().hex[:6]}_test"
    try:
        with pytest.raises(OSError, match="disk full"):
            provision_database_roles(
                admin_url=admin_test_url,
                migrator_role=tmp_mig,
                runtime_role=tmp_run,
                test_only=True,
                output_file=tmp_path / "fail.json",
            )
        eng = sa.create_engine(admin_test_url)
        try:
            with eng.connect() as c:
                leftover = c.execute(
                    sa.text("SELECT COUNT(*) FROM pg_roles WHERE rolname IN (:m, :r)"),
                    {"m": tmp_mig, "r": tmp_run},
                ).scalar_one()
                assert leftover == 0
        finally:
            eng.dispose()
    finally:
        # Restore ed_migrator_test ownership after test
        provision_database_roles(
            admin_url=admin_test_url,
            migrator_role="ed_migrator_test",
            runtime_role="ed_runtime_test",
            test_only=True,
            rotate_passwords=False,
        )

    # Worker refuses to start when EXPECTED_ALEMBIC_REVISION mismatches
    _, run_url = role_urls
    bad_worker = IngestionWorkerManager(
        settings=Settings(
            DATABASE_URL=run_url,
            EXPECTED_ALEMBIC_REVISION="0099_incompatible",
            _env_file=None,
        )
    )
    with pytest.raises(RuntimeError, match="incompatible schema revision"):
        asyncio.run(bad_worker.start())


# ----------------------------------------------------------------------
# 2. Migration 0011 Upgrade / Downgrade & Role Capability Boundaries
# ----------------------------------------------------------------------


def test_migration_0011_upgrade_downgrade_and_runtime_migration_denial(
    admin_test_url: str,
    role_urls: tuple[str, str],
) -> None:
    """Migrator executes 0011 downgrade/upgrade cleanly; runtime role is blocked from migrating."""
    mig_url, run_url = role_urls

    # Runtime role cannot run alembic downgrade/upgrade
    run_cfg = Config(str(ALEMBIC_INI_PATH))
    run_cfg.set_main_option("sqlalchemy.url", run_url)
    with pytest.raises((ProgrammingError, DBAPIError)):
        alembic.command.downgrade(run_cfg, "0010_create_ingestion_jobs_table")

    # Migrator role CAN downgrade to 0010 and upgrade back to 0011 idempotently
    mig_cfg = Config(str(ALEMBIC_INI_PATH))
    mig_cfg.set_main_option("sqlalchemy.url", mig_url)
    alembic.command.downgrade(mig_cfg, "0010_create_ingestion_jobs_table")
    alembic.command.upgrade(mig_cfg, "0011_protect_audit_logs")

    mig_eng = sa.create_engine(mig_url)
    try:
        with mig_eng.connect() as c:
            rev = c.execute(sa.text("SELECT version_num FROM alembic_version")).scalar_one()
            assert rev == "0011_protect_audit_logs"
            prosecdef = c.execute(
                sa.text("SELECT prosecdef FROM pg_proc WHERE proname = 'prevent_audit_logs_mutation'")
            ).scalar_one()
            assert prosecdef is False
    finally:
        mig_eng.dispose()


# ----------------------------------------------------------------------
# 3. Adversarial PostgreSQL Privilege Tests as real `ed_runtime_test`
# ----------------------------------------------------------------------


def _assert_denied(engine: sa.Engine, sql: str, params: dict | None = None) -> None:
    with engine.connect() as conn:
        with pytest.raises((ProgrammingError, DBAPIError)) as exc_info:
            conn.execute(sa.text(sql), params or {})
            conn.commit()
        conn.rollback()
        orig = getattr(exc_info.value, "orig", None)
        if isinstance(orig, psycopg.Error) and orig.sqlstate:
            assert orig.sqlstate in ("42501", "23503"), f"Unexpected SQLSTATE {orig.sqlstate}: {orig}"


def test_adversarial_runtime_privilege_denials_postgresql(
    admin_test_url: str,
    role_urls: tuple[str, str],
) -> None:
    """Connect directly as `ed_runtime_test` and verify all 19 adversarial privilege denials."""
    _clean_test_data(admin_test_url)
    mig_url, run_url = role_urls
    run_eng = sa.create_engine(run_url)
    mig_eng = sa.create_engine(mig_url)

    # Seed an audit log entry linked to DEFAULT_SYSTEM_USER_ID and DEFAULT_WORKSPACE_ID
    audit_id = uuid.uuid4()
    with Session(run_eng) as s:
        s.add(
            AuditLog(
                id=audit_id,
                workspace_id=DEFAULT_WORKSPACE_ID,
                actor_user_id=DEFAULT_SYSTEM_USER_ID,
                action="security.test_seed",
                target_type="audit_log",
                target_id=str(audit_id),
                outcome="success",
                details={"note": "legitimate runtime audit insert"},
            )
        )
        s.commit()

    try:
        # 1-5: DDL & TRUNCATE on operational tables
        _assert_denied(run_eng, "CREATE TABLE public.evil_table (id int)")
        _assert_denied(run_eng, "CREATE SCHEMA evil_schema")
        _assert_denied(run_eng, "ALTER TABLE public.documents ADD COLUMN evil text")
        _assert_denied(run_eng, "DROP TABLE public.documents")
        _assert_denied(run_eng, "TRUNCATE TABLE public.documents")

        # 6-12: Audit mutation, trigger tampering, ownership, self-grant
        _assert_denied(run_eng, "UPDATE public.audit_logs SET action = 'tampered' WHERE id = :id", {"id": audit_id})
        _assert_denied(run_eng, "DELETE FROM public.audit_logs WHERE id = :id", {"id": audit_id})
        _assert_denied(run_eng, "TRUNCATE TABLE public.audit_logs")
        _assert_denied(run_eng, "ALTER TABLE public.audit_logs DISABLE TRIGGER trg_audit_logs_prevent_update_delete")
        _assert_denied(run_eng, "CREATE OR REPLACE FUNCTION public.prevent_audit_logs_mutation() RETURNS TRIGGER LANGUAGE plpgsql AS $$ BEGIN RETURN NEW; END; $$")
        _assert_denied(run_eng, "ALTER TABLE public.audit_logs OWNER TO ed_runtime_test")
        # 12: Self-granting additional audit privileges has no effect (zero grant privilege)
        with run_eng.connect() as conn:
            conn.execute(sa.text("GRANT UPDATE, DELETE ON TABLE public.audit_logs TO ed_runtime_test"))
            conn.commit()
            assert conn.execute(sa.text("SELECT has_table_privilege('ed_runtime_test', 'public.audit_logs', 'UPDATE')")).scalar_one() is False
            assert conn.execute(sa.text("SELECT has_table_privilege('ed_runtime_test', 'public.audit_logs', 'DELETE')")).scalar_one() is False
            assert conn.execute(sa.text("SELECT has_table_privilege('ed_runtime_test', 'public.audit_logs', 'TRUNCATE')")).scalar_one() is False

        # 13-15: Role elevation, cluster DDL, alembic_version tampering
        _assert_denied(run_eng, "SET ROLE ed_migrator_test")
        _assert_denied(run_eng, "CREATE ROLE rogue_user WITH LOGIN")
        with run_eng.connect().execution_options(isolation_level="AUTOCOMMIT") as ac_conn:
            with pytest.raises((ProgrammingError, DBAPIError)) as exc_db:
                ac_conn.execute(sa.text("CREATE DATABASE rogue_db"))
            assert getattr(exc_db.value.orig, "sqlstate", None) == "42501"
        _assert_denied(run_eng, "UPDATE public.alembic_version SET version_num = '0001_bad'")

        # 16: Hard deletion of audit-linked identity records denied for runtime AND restricted by FK for owner
        _assert_denied(run_eng, "DELETE FROM public.users WHERE id = :u", {"u": DEFAULT_SYSTEM_USER_ID})
        _assert_denied(run_eng, "DELETE FROM public.workspaces WHERE id = :w", {"w": DEFAULT_WORKSPACE_ID})
        with Session(mig_eng) as ms:
            with pytest.raises(IntegrityError):
                ms.execute(sa.text("DELETE FROM public.users WHERE id = :u"), {"u": DEFAULT_SYSTEM_USER_ID})
                ms.commit()
            ms.rollback()

        # 17: Function privilege escalation & TEMP table denial
        _assert_denied(run_eng, "CREATE FUNCTION public.evil_fn() RETURNS int LANGUAGE sql AS $$ SELECT 1 $$")
        _assert_denied(run_eng, "CREATE TEMP TABLE tmp_evil (x int)")

        # 18: Unauthorized access to development database `evidencedesk` using test runtime credentials
        from sqlalchemy.exc import OperationalError

        dev_as_test_url = sa.engine.make_url(run_url).set(database="evidencedesk").render_as_string(hide_password=False)
        dev_eng = sa.create_engine(dev_as_test_url)
        try:
            with pytest.raises(OperationalError, match="permission denied for database"):
                with dev_eng.connect() as conn:
                    conn.execute(sa.text("SELECT 1"))
        finally:
            dev_eng.dispose()

        # Verify original audit row untouched and runtime SELECT + INSERT still succeed
        with Session(run_eng) as s:
            row = s.get(AuditLog, audit_id)
            assert row is not None and row.action == "security.test_seed"
    finally:
        run_eng.dispose()
        mig_eng.dispose()


# ----------------------------------------------------------------------
# 4. Restricted Runtime End-to-End Integration (`ed_runtime_test`)
# ----------------------------------------------------------------------


def test_restricted_runtime_end_to_end_integration(
    admin_test_url: str,
    role_urls: tuple[str, str],
    tmp_path: Path,
) -> None:
    """Run FastAPI, bootstrap CLI, durable worker, QA, and evaluation strictly under `ed_runtime_test`."""
    _clean_test_data(admin_test_url)
    _, run_url = role_urls
    storage_dir = tmp_path / "rt_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)

    rt_settings = Settings(
        DATABASE_URL=run_url,
        EXPECTED_ALEMBIC_REVISION="0011_protect_audit_logs",
        DOCUMENT_STORAGE_PATH=str(storage_dir),
        EMBEDDING_PROVIDER="mock",
        GENERATION_PROVIDER="mock",
        APP_ENV="test",
        AUTH_ENABLED=True,
        AUTH_MODE="database",
        ALLOW_LEGACY_STATIC_KEYS=False,
        INGESTION_WORKER_ENABLED=True,
        INGESTION_WORKER_CONCURRENCY=2,
        INGESTION_POLL_INTERVAL_SECONDS=0.05,
    )

    # 1. Administrator bootstrap using restricted runtime credentials
    reset_db_state()
    with Session(get_engine(settings=rt_settings)) as bs_db:
        boot = bootstrap_initial_admin(
            bs_db,
            database_name="evidencedesk_test",
            email="rt-admin@evidencedesk.local",
            app_env="test",
        )
        assert boot.status == "provisioned" and boot.raw_api_key is not None
        admin_key = boot.raw_api_key

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: rt_settings
    with TestClient(app) as client:
        # 2. Health & readiness (including schema revision check via SELECT on alembic_version)
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        # Mismatched expected revision triggers 503 cleanly
        bad_rev_settings = rt_settings.model_copy(update={"EXPECTED_ALEMBIC_REVISION": "9999_mismatch"})
        app.dependency_overrides[get_settings] = lambda: bad_rev_settings
        assert client.get("/ready").status_code == 503
        app.dependency_overrides[get_settings] = lambda: rt_settings

        # 3. Workspace, member, API-key lifecycle + audit logs
        w1 = client.post("/workspaces", headers={"X-API-Key": admin_key}, json={"name": "RT Primary", "slug": f"rt-p-{uuid.uuid4().hex[:6]}"}).json()
        w2 = client.post("/workspaces", headers={"X-API-Key": admin_key}, json={"name": "RT Iso", "slug": f"rt-i-{uuid.uuid4().hex[:6]}"}).json()
        k1_resp = client.post(
            f"/workspaces/{w1['id']}/api-keys",
            headers={"X-API-Key": admin_key},
            json={"name": "RT Key 1", "scopes": sorted(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value])},
        )
        assert k1_resp.status_code == 201
        k1 = k1_resp.json()["key"]
        k1_id = k1_resp.json()["id"]

        # Rotate key and verify audit log reads work
        rot = client.post(f"/workspaces/{w1['id']}/api-keys/{k1_id}/rotate", headers={"X-API-Key": admin_key}, json={"grace_period_seconds": 0})
        assert rot.status_code == 200
        k1_new = rot.json()["key"]

        aud = client.get(f"/workspaces/{w1['id']}/audit-logs", headers={"X-API-Key": admin_key})
        assert aud.status_code == 200 and aud.json()["total"] >= 2

        # 4. Upload + durable worker claim + chunks/embeddings + QA + cross-workspace isolation
        up = client.post(
            "/documents",
            headers={"X-API-Key": k1_new},
            files={"file": ("rt_spec.md", b"# Runtime Spec\n\nRestricted runtime role runs ingestion and QA cleanly.", "text/markdown")},
        )
        assert up.status_code == 201
        doc_id = up.json()["id"]

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = client.get(f"/documents/{doc_id}/ingestion", headers={"X-API-Key": k1_new}).json()
            if st["document_status"] == "ready" and st["job"]["status"] == "succeeded":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Restricted runtime worker did not complete ingestion.")

        qa_ok = client.post("/qa/answer", headers={"X-API-Key": k1_new}, json={"query": "What runs ingestion and QA?"})
        assert qa_ok.status_code == 200 and qa_ok.json()["is_abstained"] is False and len(qa_ok.json()["citations"]) >= 1

        qa_abs = client.post("/qa/answer", headers={"X-API-Key": k1_new}, json={"query": "Unrelated underwater pressure?", "score_threshold": 0.5})
        assert qa_abs.status_code == 200 and qa_abs.json()["is_abstained"] is True

        # Cross-workspace isolation
        k2 = client.post(
            f"/workspaces/{w2['id']}/api-keys",
            headers={"X-API-Key": admin_key},
            json={"name": "RT Key 2", "scopes": ["documents:read", "qa:answer"]},
        ).json()["key"]
        assert client.get(f"/documents/{doc_id}", headers={"X-API-Key": k2}).status_code == 404
        assert client.post("/qa/answer", headers={"X-API-Key": k2}, json={"query": "What runs ingestion and QA?"}).json()["is_abstained"] is True

        # Document deletion & workspace deactivation
        assert client.delete(f"/documents/{doc_id}", headers={"X-API-Key": k1_new}).status_code == 200
        assert client.patch(f"/workspaces/{w2['id']}", headers={"X-API-Key": admin_key}, json={"is_active": False}).status_code == 200

    # 5. Evaluation run create, read, delete strictly under ed_runtime_test
    run_eng = get_engine(settings=rt_settings)
    with Session(run_eng) as s:
        ev = EvaluationRun(
            id=uuid.uuid4(),
            dataset_id="synthetic_rt_check",
            dataset_version="1",
            split="test",
            mode="retrieval_only",
            configuration={"top_k": 5},
            provider_info={"generation_provider": "mock"},
            summary={"hit_rate": 1.0},
            duration_seconds=0.01,
        )
        s.add(ev)
        s.commit()
        assert s.get(EvaluationRun, ev.id) is not None
        s.delete(ev)
        s.commit()

    assert run_eng.pool.checkedout() == 0
    reset_db_state()
