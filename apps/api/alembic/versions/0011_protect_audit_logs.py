"""Add SQL-level append-only triggers and ON DELETE RESTRICT FKs for audit_logs.

Revision ID: 0011_protect_audit_logs
Revises: 0010_create_ingestion_jobs_table
Create Date: 2026-12-12

Protection boundaries:
- Enforces append-only behavior (`SELECT`, `INSERT` only) against restricted runtime roles
  via both SQL privileges and PostgreSQL triggers (`UPDATE`/`DELETE` row-level,
  `TRUNCATE` statement-level).
- Replaces `ON DELETE SET NULL` foreign keys on `audit_logs` with `ON DELETE RESTRICT`
  so hard deletion of referenced `users`, `workspaces`, or `api_keys` cannot silently
  rewrite historical audit identity.
- PostgreSQL table owners and superusers retain administrative override capabilities;
  this migration provides defense-in-depth rather than cryptographic tamper evidence.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011_protect_audit_logs"
down_revision: str | None = "0010_create_ingestion_jobs_table"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Enforce ON DELETE RESTRICT FKs and append-only mutation triggers on audit_logs."""
    # 1. Replace ON DELETE SET NULL with ON DELETE RESTRICT to prevent referential history rewrites
    op.drop_constraint("fk_audit_logs_workspace_id_workspaces", "audit_logs", type_="foreignkey")
    op.create_foreign_key(
        "fk_audit_logs_workspace_id_workspaces",
        "audit_logs",
        "workspaces",
        ["workspace_id"],
        ["id"],
        ondelete="RESTRICT",
    )

    op.drop_constraint("fk_audit_logs_actor_user_id_users", "audit_logs", type_="foreignkey")
    op.create_foreign_key(
        "fk_audit_logs_actor_user_id_users",
        "audit_logs",
        "users",
        ["actor_user_id"],
        ["id"],
        ondelete="RESTRICT",
    )

    op.drop_constraint("fk_audit_logs_actor_api_key_id_api_keys", "audit_logs", type_="foreignkey")
    op.create_foreign_key(
        "fk_audit_logs_actor_api_key_id_api_keys",
        "audit_logs",
        "api_keys",
        ["actor_api_key_id"],
        ["id"],
        ondelete="RESTRICT",
    )

    # 2. SECURITY INVOKER trigger function (never SECURITY DEFINER) blocking UPDATE, DELETE, TRUNCATE
    op.execute(
        """
        CREATE OR REPLACE FUNCTION public.prevent_audit_logs_mutation()
        RETURNS TRIGGER
        LANGUAGE plpgsql
        SECURITY INVOKER
        SET search_path = pg_catalog, public
        AS $$
        BEGIN
            RAISE EXCEPTION
                'audit_logs is append-only; % operations are prohibited.',
                TG_OP
                USING ERRCODE = '42501';
        END;
        $$;
        """
    )

    op.execute(
        """
        CREATE TRIGGER trg_audit_logs_prevent_update_delete
        BEFORE UPDATE OR DELETE ON public.audit_logs
        FOR EACH ROW
        EXECUTE FUNCTION public.prevent_audit_logs_mutation();
        """
    )

    op.execute(
        """
        CREATE TRIGGER trg_audit_logs_prevent_truncate
        BEFORE TRUNCATE ON public.audit_logs
        FOR EACH STATEMENT
        EXECUTE FUNCTION public.prevent_audit_logs_mutation();
        """
    )

    # 3. Ensure any provisioned restricted runtime role keeps SELECT/INSERT only on audit_logs
    op.execute(
        """
        DO $$
        DECLARE
            r_name text;
        BEGIN
            REVOKE ALL ON TABLE public.audit_logs FROM PUBLIC;
            FOREACH r_name IN ARRAY ARRAY['ed_runtime', 'ed_runtime_test']
            LOOP
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r_name) THEN
                    EXECUTE format('REVOKE ALL ON TABLE public.audit_logs FROM %I', r_name);
                    EXECUTE format('GRANT SELECT, INSERT ON TABLE public.audit_logs TO %I', r_name);
                END IF;
            END LOOP;
        END
        $$;
        """
    )


def downgrade() -> None:
    """Remove SQL-level audit_logs triggers and restore ON DELETE SET NULL foreign keys."""
    op.execute("DROP TRIGGER IF EXISTS trg_audit_logs_prevent_truncate ON public.audit_logs;")
    op.execute("DROP TRIGGER IF EXISTS trg_audit_logs_prevent_update_delete ON public.audit_logs;")
    op.execute("DROP FUNCTION IF EXISTS public.prevent_audit_logs_mutation();")

    op.drop_constraint("fk_audit_logs_actor_api_key_id_api_keys", "audit_logs", type_="foreignkey")
    op.create_foreign_key(
        "fk_audit_logs_actor_api_key_id_api_keys",
        "audit_logs",
        "api_keys",
        ["actor_api_key_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.drop_constraint("fk_audit_logs_actor_user_id_users", "audit_logs", type_="foreignkey")
    op.create_foreign_key(
        "fk_audit_logs_actor_user_id_users",
        "audit_logs",
        "users",
        ["actor_user_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.drop_constraint("fk_audit_logs_workspace_id_workspaces", "audit_logs", type_="foreignkey")
    op.create_foreign_key(
        "fk_audit_logs_workspace_id_workspaces",
        "audit_logs",
        "workspaces",
        ["workspace_id"],
        ["id"],
        ondelete="SET NULL",
    )
