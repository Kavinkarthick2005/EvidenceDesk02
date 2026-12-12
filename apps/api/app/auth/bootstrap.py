"""Local-only CLI for secure initial global administrator and workspace bootstrap.

Security properties:
- Never exposed over HTTP.
- Never promotes existing non-superuser accounts merely because of matching email.
- Verifies explicit database target identity and refuses evaluation databases.
- Idempotent unless `--rotate` is explicitly requested to replace the active bootstrap key.
- Never prints secrets to logs or accepts secrets via command-line arguments.
- Applies owner-only ACLs (`icacls` on Windows, `chmod 0600` on POSIX) when writing `--output-file`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import sqlalchemy as sa
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.auth.audit import record_audit_success
from app.auth.crypto import generate_api_key
from app.auth.permissions import GLOBAL_SUPERUSER_SCOPES, ROLE_PERMISSIONS, WorkspaceRole
from app.core.config import Settings, get_settings
from app.models.api_key import APIKey
from app.models.user import User
from app.models.workspace import DEFAULT_WORKSPACE_ID, Workspace, WorkspaceMember

FORBIDDEN_BOOTSTRAP_DATABASES: frozenset[str] = frozenset({"evidencedesk_eval"})


class BootstrapError(RuntimeError):
    """Raised when bootstrap target verification or security invariants fail."""


@dataclass(frozen=True)
class BootstrapResult:
    """Outcome of an idempotent administrator bootstrap run."""

    status: str  # "provisioned", "rotated", or "already_provisioned"
    database_name: str
    user_id: uuid.UUID
    workspace_id: uuid.UUID
    api_key_id: uuid.UUID | None
    key_prefix: str | None
    raw_api_key: str | None


def verify_bootstrap_database_target(
    database_url: str,
    *,
    expected_db: str | None = None,
) -> str:
    """Verify the target database URL points to a valid non-evaluation database."""
    try:
        parsed = make_url(database_url)
    except Exception as exc:
        raise BootstrapError("Invalid database URL configured for bootstrap.") from exc

    db_name = (parsed.database or "").strip()
    if not db_name:
        raise BootstrapError("Database URL must specify an explicit target database name.")

    if db_name.lower() in FORBIDDEN_BOOTSTRAP_DATABASES:
        raise BootstrapError(f"Bootstrap explicitly refuses evaluation database '{db_name}'.")

    if expected_db is not None and db_name != expected_db.strip():
        raise BootstrapError(
            f"Database target mismatch: resolved '{db_name}', expected '{expected_db.strip()}'."
        )
    return db_name


def restrict_secret_file_permissions(path: Path) -> None:
    """Apply strict owner-only permissions on Windows (`icacls`) and POSIX (`chmod 0600`)."""
    if os.name == "nt":
        current_user = os.environ.get("USERNAME") or getpass.getuser()
        user_domain = os.environ.get("USERDOMAIN")
        principal = f"{user_domain}\\{current_user}" if user_domain else current_user

        # Remove inherited ACLs and grant exclusive Full Control to the current owner.
        cmd = ["icacls", str(path), "/inheritance:r", "/grant:r", f"{principal}:F"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            raise BootstrapError(
                f"Failed to apply strict Windows ACL permissions via icacls: {proc.stderr.strip() or proc.stdout.strip()}"
            )
    else:
        os.chmod(path, 0o600)


def write_one_time_secret_file(path: Path, result: BootstrapResult) -> None:
    """Write newly generated bootstrap credentials to a restricted file."""
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": result.status,
        "database_name": result.database_name,
        "user_id": str(result.user_id),
        "workspace_id": str(result.workspace_id),
        "api_key_id": str(result.api_key_id) if result.api_key_id else None,
        "key_prefix": result.key_prefix,
        "api_key": result.raw_api_key,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    serialized = json.dumps(payload, indent=2) + "\n"

    if os.name == "nt":
        # Protect the empty file via Windows ACLs BEFORE writing secret bytes.
        resolved.write_text("", encoding="utf-8")
        restrict_secret_file_permissions(resolved)
        resolved.write_text(serialized, encoding="utf-8")
    else:
        fd = os.open(resolved, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
        except Exception:
            resolved.unlink(missing_ok=True)
            raise
        restrict_secret_file_permissions(resolved)


def bootstrap_initial_admin(
    db: Session,
    *,
    database_name: str,
    email: str,
    display_name: str = "Initial Global Administrator",
    workspace_slug: str = "default",
    workspace_name: str = "Default Workspace",
    key_name: str = "Initial Admin Bootstrap Key",
    rotate: bool = False,
    app_env: str = "production",
) -> BootstrapResult:
    """Idempotently provision a global superuser, owner membership, and API key.

    Refuses to escalate an existing non-superuser user matching `email`.
    Requires explicit `rotate=True` to issue a replacement key when an active
    bootstrap key already exists.
    """
    normalized_email = email.strip().lower()
    if not normalized_email or "@" not in normalized_email or " " in normalized_email:
        raise BootstrapError("Bootstrap administrator email must be a valid non-empty email address.")

    clean_slug = workspace_slug.strip().lower()
    if not clean_slug:
        raise BootstrapError("Workspace slug cannot be empty.")

    # Serialize concurrent bootstrap executions on PostgreSQL via advisory xact lock.
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        lock_digest = hashlib.sha256(f"evidencedesk:bootstrap:{clean_slug}".encode("utf-8")).digest()[:8]
        lock_key = int.from_bytes(lock_digest, byteorder="big", signed=True)
        db.execute(sa.text("SELECT pg_advisory_xact_lock(:lock_key)"), {"lock_key": lock_key})

    # 1. Resolve or create superuser safely (never silently promote non-superuser by email)
    existing_user = db.execute(
        sa.select(User).where(sa.func.lower(User.email) == normalized_email)
    ).scalar_one_or_none()
    if existing_user is not None:
        if not existing_user.is_superuser:
            raise BootstrapError(
                "Refusing to escalate an existing non-superuser account matching the bootstrap email."
            )
        if not existing_user.is_active:
            raise BootstrapError("Existing superuser account is inactive; refusing automatic reactivation.")
        admin_user = existing_user
    else:
        admin_user = User(
            id=uuid.uuid4(),
            email=normalized_email,
            display_name=display_name.strip() or "Initial Global Administrator",
            is_active=True,
            is_superuser=True,
        )
        db.add(admin_user)
        db.flush()

    # 2. Resolve or create target workspace
    workspace = db.execute(
        sa.select(Workspace).where(Workspace.slug == clean_slug).with_for_update()
    ).scalar_one_or_none()
    if workspace is None:
        ws_id = DEFAULT_WORKSPACE_ID if clean_slug == "default" else uuid.uuid4()
        if clean_slug == "default":
            id_conflict = db.execute(
                sa.select(Workspace).where(Workspace.id == DEFAULT_WORKSPACE_ID)
            ).scalar_one_or_none()
            if id_conflict is not None:
                ws_id = uuid.uuid4()
        workspace = Workspace(
            id=ws_id,
            name=workspace_name.strip() or "Default Workspace",
            slug=clean_slug,
            created_by_user_id=admin_user.id,
            is_active=True,
        )
        db.add(workspace)
        db.flush()
    elif not workspace.is_active:
        raise BootstrapError(f"Target workspace '{workspace.slug}' is inactive.")

    # 3. Ensure OWNER membership
    membership = db.execute(
        sa.select(WorkspaceMember)
        .where(
            WorkspaceMember.workspace_id == workspace.id,
            WorkspaceMember.user_id == admin_user.id,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if membership is None:
        membership = WorkspaceMember(
            id=uuid.uuid4(),
            workspace_id=workspace.id,
            user_id=admin_user.id,
            role=WorkspaceRole.OWNER.value,
            is_active=True,
        )
        db.add(membership)
        db.flush()
    else:
        if not membership.is_active or membership.role != WorkspaceRole.OWNER.value:
            raise BootstrapError(
                "Existing membership for bootstrap superuser is inactive or not 'owner'."
            )

    # 4. Inspect existing active bootstrap keys
    now = datetime.now(timezone.utc)
    active_keys = list(
        db.execute(
            sa.select(APIKey)
            .where(
                APIKey.workspace_id == workspace.id,
                APIKey.user_id == admin_user.id,
                APIKey.name == key_name,
                APIKey.is_active.is_(True),
                sa.or_(APIKey.expires_at.is_(None), APIKey.expires_at > now),
            )
            .with_for_update()
        ).scalars()
    )

    if active_keys and not rotate:
        db.commit()
        existing_key = active_keys[0]
        return BootstrapResult(
            status="already_provisioned",
            database_name=database_name,
            user_id=admin_user.id,
            workspace_id=workspace.id,
            api_key_id=existing_key.id,
            key_prefix=existing_key.key_prefix,
            raw_api_key=None,
        )

    all_admin_scopes = sorted(
        set(ROLE_PERMISSIONS[WorkspaceRole.OWNER.value]) | set(GLOBAL_SUPERUSER_SCOPES)
    )
    raw_key, key_prefix, hashed_secret = generate_api_key(env=app_env, name=key_name)
    new_key = APIKey(
        id=uuid.uuid4(),
        user_id=admin_user.id,
        workspace_id=workspace.id,
        key_prefix=key_prefix,
        hashed_secret=hashed_secret,
        name=key_name,
        scopes=all_admin_scopes,
        is_active=True,
        expires_at=None,
    )
    db.add(new_key)
    db.flush()

    replaced_id: uuid.UUID | None = None
    for prior_key in active_keys:
        prior_key.is_active = False
        if prior_key.replaced_by_key_id is None:
            prior_key.replaced_by_key_id = new_key.id
        replaced_id = prior_key.id

    status_label = "rotated" if active_keys else "provisioned"
    action_label = "bootstrap.admin_rotate" if active_keys else "bootstrap.admin_provision"

    if sa.inspect(db.get_bind()).has_table("audit_logs"):
        record_audit_success(
            db,
            workspace_id=workspace.id,
            actor_user_id=admin_user.id,
            actor_api_key_id=new_key.id,
            action=action_label,
            target_type="api_key",
            target_id=new_key.id,
            details={
                "key_prefix": new_key.key_prefix,
                "scopes": all_admin_scopes,
                "replaced_key_id": str(replaced_id) if replaced_id else None,
            },
        )

    db.commit()
    return BootstrapResult(
        status=status_label,
        database_name=database_name,
        user_id=admin_user.id,
        workspace_id=workspace.id,
        api_key_id=new_key.id,
        key_prefix=new_key.key_prefix,
        raw_api_key=raw_key,
    )


def _resolve_database_url(settings: Settings, *, target: str) -> str:
    if target == "test":
        test_url = os.environ.get("TEST_DATABASE_URL")
        if not test_url:
            raise BootstrapError("TEST_DATABASE_URL environment variable must be set when --target test.")
        return test_url
    return settings.DATABASE_URL


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Provision initial EvidenceDesk global superuser and owner API key locally."
    )
    parser.add_argument("--email", required=True, help="Email address for the initial global superuser.")
    parser.add_argument(
        "--display-name",
        default="Initial Global Administrator",
        help="Display name for the superuser account.",
    )
    parser.add_argument(
        "--workspace-slug",
        default="default",
        help="Target workspace slug (created if absent).",
    )
    parser.add_argument(
        "--workspace-name",
        default="Default Workspace",
        help="Display name when creating a new workspace.",
    )
    parser.add_argument(
        "--key-name",
        default="Initial Admin Bootstrap Key",
        help="Name metadata for the generated API key.",
    )
    parser.add_argument(
        "--expected-db",
        required=True,
        help="Explicit PostgreSQL database name guard (e.g. evidencedesk_test).",
    )
    parser.add_argument(
        "--target",
        choices=["configured", "test"],
        default="configured",
        help="Select DATABASE_URL ('configured') or TEST_DATABASE_URL ('test') without passing secrets in argv.",
    )
    parser.add_argument(
        "--rotate",
        action="store_true",
        help="Explicitly revoke and replace an existing active bootstrap API key.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Write the one-time secret JSON payload to a permission-hardened file instead of stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    settings = get_settings()
    db_url = _resolve_database_url(settings, target=args.target)
    db_name = verify_bootstrap_database_target(db_url, expected_db=args.expected_db)

    engine = sa.create_engine(db_url, pool_pre_ping=True)
    session_local = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    try:
        with session_local() as session:
            result = bootstrap_initial_admin(
                session,
                database_name=db_name,
                email=args.email,
                display_name=args.display_name,
                workspace_slug=args.workspace_slug,
                workspace_name=args.workspace_name,
                key_name=args.key_name,
                rotate=args.rotate,
                app_env=settings.APP_ENV,
            )
    finally:
        engine.dispose()

    if args.output_file is not None and result.raw_api_key is not None:
        write_one_time_secret_file(args.output_file, result)
        summary = {
            "status": result.status,
            "database_name": result.database_name,
            "user_id": str(result.user_id),
            "workspace_id": str(result.workspace_id),
            "api_key_id": str(result.api_key_id),
            "key_prefix": result.key_prefix,
            "output_file": str(args.output_file.resolve()),
        }
        print(json.dumps(summary, indent=2))
    else:
        summary = {
            "status": result.status,
            "database_name": result.database_name,
            "user_id": str(result.user_id),
            "workspace_id": str(result.workspace_id),
            "api_key_id": str(result.api_key_id) if result.api_key_id else None,
            "key_prefix": result.key_prefix,
            "api_key": result.raw_api_key,
        }
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BootstrapError as exc:
        print(f"Bootstrap error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
