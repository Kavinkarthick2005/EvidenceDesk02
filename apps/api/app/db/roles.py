"""Idempotent, explicitly invoked PostgreSQL role provisioning and least-privilege grant management.

Cluster-wide roles are separated from Alembic database-local migrations:
- Migration/owner role (e.g., `ed_migrator` or `ed_migrator_test`): owns schema tables and runs Alembic.
- Restricted runtime role (e.g., `ed_runtime` or `ed_runtime_test`): runs FastAPI and ingestion workers
  with minimal DML grants (`SELECT, INSERT` only on `audit_logs`, `SELECT` only on `alembic_version`,
  no `DELETE` on identity/tenant tables, no DDL, no `TEMP`, no `PUBLIC` write escalation).

Security invariants:
- Never embeds passwords in source code or migrations.
- Never prints raw passwords or password-bearing database URLs.
- Protects generated credential files with strict owner-only ACLs before writing secrets.
- In isolated test mode, restricts target roles strictly to `*_test` databases without touching
  development (`evidencedesk`) roles, ownership, passwords, or grants.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import sys
from typing import Sequence

import sqlalchemy as sa
from sqlalchemy.engine import URL, make_url

from app.auth.bootstrap import restrict_secret_file_permissions

FORBIDDEN_ROLE_PROVISION_DBS: frozenset[str] = frozenset({"evidencedesk_eval"})
_IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_]{1,62}$")

# Least-privilege table matrix for the restricted runtime role
RUNTIME_TABLE_PRIVILEGES: dict[str, tuple[str, ...]] = {
    "users": ("SELECT", "INSERT", "UPDATE"),
    "workspaces": ("SELECT", "INSERT", "UPDATE"),
    "workspace_memberships": ("SELECT", "INSERT", "UPDATE"),
    "api_keys": ("SELECT", "INSERT", "UPDATE"),
    "documents": ("SELECT", "INSERT", "UPDATE", "DELETE"),
    "chunks": ("SELECT", "INSERT", "UPDATE", "DELETE"),
    "chunk_embeddings": ("SELECT", "INSERT", "UPDATE", "DELETE"),
    "ingestion_jobs": ("SELECT", "INSERT", "UPDATE", "DELETE"),
    "evaluation_runs": ("SELECT", "INSERT", "UPDATE", "DELETE"),
    "evaluation_results": ("SELECT", "INSERT", "UPDATE", "DELETE"),
    "audit_logs": ("SELECT", "INSERT"),
    "alembic_version": ("SELECT",),
}

MANAGED_TABLES: tuple[str, ...] = tuple(RUNTIME_TABLE_PRIVILEGES.keys())


class RoleProvisioningError(RuntimeError):
    """Raised when PostgreSQL role provisioning invariants or safety guards fail."""


@dataclass(frozen=True)
class ProvisionedRolesResult:
    """Non-sensitive summary of provisioned PostgreSQL roles."""

    database_name: str
    migrator_role: str
    runtime_role: str
    migrator_created: bool
    runtime_created: bool
    tables_updated: int
    output_file: str | None = None


def _validate_identifier(name: str, label: str) -> str:
    clean = (name or "").strip()
    if not _IDENTIFIER_RE.match(clean):
        raise RoleProvisioningError(
            f"Invalid PostgreSQL identifier for {label}: must match ^[a-z][a-z0-9_]{{1,62}}$."
        )
    return clean


def _quote_ident(ident: str) -> str:
    clean = _validate_identifier(ident, "identifier")
    return f'"{clean}"'


def _verify_target_database(admin_url: str, *, test_only: bool) -> tuple[str, URL]:
    try:
        parsed = make_url(admin_url)
    except Exception as exc:
        raise RoleProvisioningError("Malformed PostgreSQL admin URL.") from exc

    if not parsed.drivername.startswith("postgresql"):
        raise RoleProvisioningError("Role provisioning supports PostgreSQL databases only.")

    db_name = (parsed.database or "").strip()
    if not db_name:
        raise RoleProvisioningError("Admin database URL must specify a target database.")
    if db_name.lower() in FORBIDDEN_ROLE_PROVISION_DBS:
        raise RoleProvisioningError(f"Role provisioning refuses evaluation database '{db_name}'.")
    if test_only and not db_name.endswith("_test"):
        raise RoleProvisioningError(
            f"Test-only role provisioning requires a '*_test' database, got '{db_name}'."
        )
    return db_name, parsed


def _build_role_url(base_url: URL, *, username: str, password: str) -> str:
    return base_url.set(username=username, password=password).render_as_string(hide_password=False)


def _upsert_role(
    conn: sa.Connection,
    *,
    role_name: str,
    password: str,
    rotate: bool,
) -> bool:
    """Create or update a non-privileged LOGIN role. Returns True if newly created."""
    exists = bool(
        conn.execute(
            sa.text("SELECT EXISTS(SELECT 1 FROM pg_roles WHERE rolname = :r)"),
            {"r": role_name},
        ).scalar_one()
    )
    quoted_role = _quote_ident(role_name)
    if not exists:
        conn.execute(
            sa.text(
                "SELECT set_config('ed.role_pw', :pw, false);"
            ),
            {"pw": password},
        )
        conn.execute(
            sa.text(
                "DO $$ BEGIN "
                f"EXECUTE format('CREATE ROLE %I WITH LOGIN PASSWORD %L "
                "NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS NOINHERIT', "
                f"'{role_name}', current_setting('ed.role_pw')); "
                "END $$;"
            )
        )
        conn.execute(sa.text("SELECT set_config('ed.role_pw', '', false)"))
        return True

    # Safety check: verify existing role has no elevated flags or unrelated memberships
    flags = conn.execute(
        sa.text(
            "SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls "
            "FROM pg_roles WHERE rolname = :r"
        ),
        {"r": role_name},
    ).one()
    if any(flags):
        raise RoleProvisioningError(
            f"Refusing to reuse elevated PostgreSQL role '{role_name}'."
        )

    memberships = conn.execute(
        sa.text(
            "SELECT r.rolname FROM pg_auth_members m "
            "JOIN pg_roles r ON r.oid = m.roleid "
            "JOIN pg_roles u ON u.oid = m.member "
            "WHERE u.rolname = :r"
        ),
        {"r": role_name},
    ).scalars().all()
    if memberships:
        raise RoleProvisioningError(
            f"Refusing to reuse role '{role_name}' with unexpected memberships: {list(memberships)}."
        )

    if rotate:
        conn.execute(
            sa.text("SELECT set_config('ed.role_pw', :pw, false)"),
            {"pw": password},
        )
        conn.execute(
            sa.text(
                "DO $$ BEGIN "
                f"EXECUTE format('ALTER ROLE %I WITH LOGIN PASSWORD %L "
                "NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS NOINHERIT', "
                f"'{role_name}', current_setting('ed.role_pw')); "
                "END $$;"
            )
        )
        conn.execute(sa.text("SELECT set_config('ed.role_pw', '', false)"))
    return False


def _apply_database_and_schema_grants(
    conn: sa.Connection,
    *,
    db_name: str,
    migrator_role: str,
    runtime_role: str,
) -> int:
    q_db = _quote_ident(db_name)
    q_mig = _quote_ident(migrator_role)
    q_run = _quote_ident(runtime_role)

    # Lock down implicit PUBLIC access on the target database & public schema
    conn.execute(sa.text(f"GRANT ALL ON DATABASE {q_db} TO CURRENT_USER"))
    conn.execute(sa.text(f"REVOKE ALL ON DATABASE {q_db} FROM PUBLIC"))
    conn.execute(sa.text(f"GRANT CONNECT, TEMP ON DATABASE {q_db} TO {q_mig}"))
    conn.execute(sa.text(f"GRANT CONNECT ON DATABASE {q_db} TO {q_run}"))

    conn.execute(sa.text("REVOKE CREATE ON SCHEMA public FROM PUBLIC"))
    conn.execute(sa.text(f"GRANT USAGE, CREATE ON SCHEMA public TO {q_mig}"))
    conn.execute(sa.text(f"GRANT USAGE ON SCHEMA public TO {q_run}"))

    # Revoke any accidental PUBLIC grants on tables in public schema
    conn.execute(sa.text("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC"))

    existing_tables = set(
        conn.execute(
            sa.text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        ).scalars().all()
    )

    updated_count = 0
    for table_name, privileges in RUNTIME_TABLE_PRIVILEGES.items():
        if table_name not in existing_tables:
            continue
        q_tbl = _quote_ident(table_name)
        conn.execute(sa.text(f"ALTER TABLE public.{q_tbl} OWNER TO {q_mig}"))
        conn.execute(sa.text(f"GRANT ALL ON TABLE public.{q_tbl} TO {q_mig}"))
        conn.execute(sa.text(f"REVOKE ALL ON TABLE public.{q_tbl} FROM {q_run}"))
        priv_sql = ", ".join(privileges)
        conn.execute(sa.text(f"GRANT {priv_sql} ON TABLE public.{q_tbl} TO {q_run}"))
        updated_count += 1

    # Explicitly harden any sequences owned by public schema tables (if added in future)
    conn.execute(sa.text("REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM PUBLIC"))

    # Transfer ownership of audit trigger function if already created by 0011
    has_audit_fn = bool(
        conn.execute(
            sa.text(
                "SELECT EXISTS(SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace "
                "WHERE n.nspname='public' AND p.proname='prevent_audit_logs_mutation')"
            )
        ).scalar_one()
    )
    if has_audit_fn:
        conn.execute(sa.text(f"ALTER FUNCTION public.prevent_audit_logs_mutation() OWNER TO {q_mig}"))

    return updated_count


def _write_credentials_file(
    output_file: Path,
    *,
    database_name: str,
    migrator_role: str,
    runtime_role: str,
    migrator_url: str,
    runtime_url: str,
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = output_file.with_name(f".{output_file.name}.{secrets.token_hex(6)}.tmp")
    payload = {
        "database": database_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "MIGRATION_DATABASE_URL": migrator_url,
        "DATABASE_URL": runtime_url,
        "migrator_role": migrator_role,
        "runtime_role": runtime_role,
    }
    try:
        tmp_file.touch(exist_ok=False)
        restrict_secret_file_permissions(tmp_file)
        tmp_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_file, output_file)
        restrict_secret_file_permissions(output_file)
    except Exception:
        try:
            tmp_file.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _cleanup_newly_created_roles(conn: sa.Connection, db_name: str, roles_to_drop: list[str]) -> None:
    q_db = _quote_ident(db_name)
    for rname in roles_to_drop:
        q_role = _quote_ident(rname)
        try:
            conn.execute(sa.text(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {q_role}"))
            conn.execute(sa.text(f"REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {q_role}"))
            conn.execute(sa.text(f"REVOKE ALL ON SCHEMA public FROM {q_role}"))
            conn.execute(sa.text(f"REVOKE ALL ON DATABASE {q_db} FROM {q_role}"))
            conn.execute(sa.text(f"REASSIGN OWNED BY {q_role} TO CURRENT_USER"))
            conn.execute(sa.text(f"DROP ROLE IF EXISTS {q_role}"))
        except Exception:
            pass


def provision_database_roles(
    *,
    admin_url: str,
    migrator_role: str = "ed_migrator_test",
    runtime_role: str = "ed_runtime_test",
    test_only: bool = True,
    rotate_passwords: bool = False,
    output_file: Path | None = None,
    migrator_password: str | None = None,
    runtime_password: str | None = None,
) -> tuple[ProvisionedRolesResult, str, str]:
    """Idempotently provision least-privilege migration and runtime roles for a target database.

    Returns `(summary, migration_database_url, runtime_database_url)`.
    """
    db_name, parsed_admin = _verify_target_database(admin_url, test_only=test_only)
    mig_name = _validate_identifier(migrator_role, "migrator_role")
    run_name = _validate_identifier(runtime_role, "runtime_role")
    if mig_name == run_name:
        raise RoleProvisioningError("migrator_role and runtime_role must be distinct.")
    if parsed_admin.username and parsed_admin.username in (mig_name, run_name):
        raise RoleProvisioningError(
            "Provisioning refuses to modify the current administrative connection role."
        )

    if test_only and (not mig_name.endswith("_test") or not run_name.endswith("_test")):
        raise RoleProvisioningError(
            "Test-only provisioning requires role names ending with '_test' to isolate from development."
        )

    mig_pw = migrator_password or secrets.token_urlsafe(32)
    run_pw = runtime_password or secrets.token_urlsafe(32)

    mig_created = False
    run_created = False
    engine = sa.create_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        with engine.connect() as conn:
            try:
                mig_created = _upsert_role(
                    conn,
                    role_name=mig_name,
                    password=mig_pw,
                    rotate=rotate_passwords,
                )
                run_created = _upsert_role(
                    conn,
                    role_name=run_name,
                    password=run_pw,
                    rotate=rotate_passwords,
                )
                tables_updated = _apply_database_and_schema_grants(
                    conn,
                    db_name=db_name,
                    migrator_role=mig_name,
                    runtime_role=run_name,
                )
                mig_url = _build_role_url(parsed_admin, username=mig_name, password=mig_pw)
                run_url = _build_role_url(parsed_admin, username=run_name, password=run_pw)
                if output_file is not None:
                    _write_credentials_file(
                        output_file,
                        database_name=db_name,
                        migrator_role=mig_name,
                        runtime_role=run_name,
                        migrator_url=mig_url,
                        runtime_url=run_url,
                    )
            except Exception:
                to_drop = [
                    r for r, created in ((run_name, run_created), (mig_name, mig_created)) if created
                ]
                _cleanup_newly_created_roles(conn, db_name, to_drop)
                raise
    finally:
        engine.dispose()

    result = ProvisionedRolesResult(
        database_name=db_name,
        migrator_role=mig_name,
        runtime_role=run_name,
        migrator_created=mig_created,
        runtime_created=run_created,
        tables_updated=tables_updated,
        output_file=str(output_file) if output_file is not None else None,
    )
    return result, mig_url, run_url


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently provision least-privilege PostgreSQL migration and runtime roles.",
    )
    parser.add_argument(
        "--admin-env",
        default="ADMIN_DATABASE_URL",
        help="Environment variable containing the administrative PostgreSQL URL (default: ADMIN_DATABASE_URL).",
    )
    parser.add_argument("--migrator-role", default="ed_migrator_test")
    parser.add_argument("--runtime-role", default="ed_runtime_test")
    parser.add_argument(
        "--allow-non-test",
        action="store_true",
        help="Explicitly allow provisioning roles on a non-*_test database.",
    )
    parser.add_argument(
        "--rotate-passwords",
        action="store_true",
        help="Rotate passwords if the target roles already exist.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Protected JSON file path where generated connection credentials are written.",
    )
    args = parser.parse_args(argv)

    admin_url = os.environ.get(args.admin_env, "").strip()
    if not admin_url:
        print(f"Error: environment variable '{args.admin_env}' is not set.", file=sys.stderr)
        return 2

    res, _, _ = provision_database_roles(
        admin_url=admin_url,
        migrator_role=args.migrator_role,
        runtime_role=args.runtime_role,
        test_only=not args.allow_non_test,
        rotate_passwords=args.rotate_passwords,
        output_file=args.output_file,
    )
    print(
        json.dumps(
            {
                "database": res.database_name,
                "migrator_role": res.migrator_role,
                "runtime_role": res.runtime_role,
                "migrator_created": res.migrator_created,
                "runtime_created": res.runtime_created,
                "tables_updated": res.tables_updated,
                "output_file": res.output_file,
            },
            indent=2,
        )
    )
    return 0


def verify_runtime_database_privileges(settings) -> None:
    """Verify actual PostgreSQL role attributes, memberships, SET ROLE paths & effective privileges in production.

    Refuses superuser/DDL/owner roles, inherited/member escalation paths, TEMP/CREATE on DB/schema,
    or roles able to mutate `audit_logs` or `alembic_version`. Never bypassed by DB name suffix.
    """
    if getattr(settings, "APP_ENV", "").lower().strip() != "production":
        return

    parsed = make_url(settings.DATABASE_URL)
    if not parsed.drivername.startswith("postgresql"):
        return

    eng = sa.create_engine(settings.DATABASE_URL, pool_pre_ping=True)
    try:
        with eng.connect() as conn:
            current_user = conn.execute(sa.text("SELECT CURRENT_USER")).scalar_one()
            flags = conn.execute(
                sa.text(
                    "SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls "
                    "FROM pg_roles WHERE rolname = CURRENT_USER"
                )
            ).one()
            if any(flags):
                raise RoleProvisioningError(
                    "Unsafe production runtime role: PostgreSQL role holds elevated attributes."
                )

            # Check SET ROLE / inherited escalation paths via role memberships
            elevated_roles = conn.execute(
                sa.text(
                    "SELECT rolname FROM pg_roles "
                    "WHERE rolname <> CURRENT_USER "
                    "AND (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls)"
                )
            ).scalars().all()
            for er in elevated_roles:
                if conn.execute(sa.text("SELECT pg_has_role(CURRENT_USER, :r, 'MEMBER')"), {"r": er}).scalar_one():
                    raise RoleProvisioningError(
                        f"Unsafe production runtime role: membership escalation path to elevated role '{er}'."
                    )

            for db_priv in ("CREATE", "TEMP"):
                if conn.execute(
                    sa.text("SELECT has_database_privilege(CURRENT_USER, current_database(), :p)"),
                    {"p": db_priv},
                ).scalar_one():
                    raise RoleProvisioningError(
                        f"Unsafe production runtime role: role holds '{db_priv}' privilege on database."
                    )

            if conn.execute(sa.text("SELECT has_schema_privilege(CURRENT_USER, 'public', 'CREATE')")).scalar_one():
                raise RoleProvisioningError(
                    "Unsafe production runtime role: role holds CREATE privilege on schema 'public'."
                )

            for protected_tbl in ("audit_logs", "alembic_version"):
                has_tbl = bool(
                    conn.execute(
                        sa.text(
                            "SELECT EXISTS(SELECT 1 FROM pg_tables WHERE schemaname='public' AND tablename=:t)"
                        ),
                        {"t": protected_tbl},
                    ).scalar_one()
                )
                if not has_tbl:
                    continue
                owner = conn.execute(
                    sa.text("SELECT tableowner FROM pg_tables WHERE schemaname='public' AND tablename=:t"),
                    {"t": protected_tbl},
                ).scalar_one()
                if owner == current_user or conn.execute(
                    sa.text("SELECT pg_has_role(CURRENT_USER, :o, 'MEMBER')"),
                    {"o": owner},
                ).scalar_one():
                    raise RoleProvisioningError(
                        f"Unsafe production runtime role: role owns or can SET ROLE to owner of '{protected_tbl}'."
                    )

            for priv in ("UPDATE", "DELETE", "TRUNCATE"):
                if conn.execute(
                    sa.text("SELECT has_table_privilege(CURRENT_USER, 'public.audit_logs', :p)"),
                    {"p": priv},
                ).scalar_one():
                    raise RoleProvisioningError(
                        f"Unsafe production runtime role: role holds '{priv}' privilege on 'audit_logs'."
                    )
            for priv in ("INSERT", "UPDATE", "DELETE"):
                if conn.execute(
                    sa.text("SELECT has_table_privilege(CURRENT_USER, 'public.alembic_version', :p)"),
                    {"p": priv},
                ).scalar_one():
                    raise RoleProvisioningError(
                        f"Unsafe production runtime role: role holds '{priv}' privilege on 'alembic_version'."
                    )
    finally:
        eng.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
