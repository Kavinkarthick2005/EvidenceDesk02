"""Isolated PostgreSQL tests for Stage 9.2B Checkpoint 1:

1. Test 1: Upgrade from 0006 on empty database (tables, columns, indexes, constraints, seed records).
2. Test 2: Migration with legacy data (backfill to Default Workspace, NOT NULL enforcement).
3. Test 3: Constraint verification (slug, email, membership composite unique, role check constraint).
4. Test 4: Database-enforced relationship integrity (cross-workspace chunk/embedding FK rejection).
5. Test 5: Downgrade safety (clean removal from 0008 -> 0007 -> 0006).
6. Test 6: Authentication foundation (crypto, key parsing, hashing, effective scopes, SecurityContext).
"""

from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from pathlib import Path
import uuid

import alembic.command
from alembic.config import Config
import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.auth.crypto import generate_api_key, hash_secret, parse_raw_api_key, verify_secret
from app.auth.permissions import Scope, WorkspaceRole, get_effective_scopes
from app.auth.schemas import SecurityContext
from app.auth.service import AuthenticationError, authenticate_api_key
from tests.conftest import get_isolated_test_database_url

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_INI_PATH = str(PROJECT_ROOT / "alembic.ini")

DEFAULT_SYSTEM_USER_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")
DEFAULT_WORKSPACE_ID = uuid.UUID("00000000-0000-0000-0000-000000000002")
DEFAULT_MEMBERSHIP_ID = uuid.UUID("00000000-0000-0000-0000-000000000003")


@pytest.fixture(scope="module")
def pg_test_engine() -> Generator[sa.Engine, None, None]:
    """Provide a validated Engine connected directly to evidencedesk_test."""
    db_url = get_isolated_test_database_url()
    engine = sa.create_engine(db_url, isolation_level="AUTOCOMMIT")
    yield engine
    engine.dispose()


def get_alembic_config(db_url: str) -> Config:
    """Construct an Alembic Config pointing to alembic.ini with the test database URL."""
    import os
    parsed = sa.engine.make_url(db_url)
    if not (parsed.database and parsed.database.endswith("_test")):
        raise RuntimeError(
            f"CRITICAL SAFETY VIOLATION: Migration test target must end with '_test', got '{parsed.database}'"
        )
    os.environ["DATABASE_URL"] = db_url
    os.environ["TEST_ISOLATION_GUARD"] = "1"
    cfg = Config(ALEMBIC_INI_PATH)
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def get_current_revision(engine: sa.Engine) -> str | None:
    """Query alembic_version table."""
    with engine.connect() as conn:
        result = conn.execute(sa.text("SELECT version_num FROM alembic_version")).scalar()
        return str(result) if result else None


def clean_tables(engine: sa.Engine) -> None:
    """Truncate or delete test data from tables."""
    with engine.connect() as conn:
        inspector = sa.inspect(engine)
        table_names = inspector.get_table_names()
        if "chunk_embeddings" in table_names:
            conn.execute(sa.text("DELETE FROM chunk_embeddings"))
        if "chunks" in table_names:
            conn.execute(sa.text("DELETE FROM chunks"))
        if "documents" in table_names:
            conn.execute(sa.text("DELETE FROM documents"))
        if "api_keys" in table_names:
            conn.execute(sa.text("DELETE FROM api_keys"))
        if "workspace_memberships" in table_names:
            conn.execute(sa.text(f"DELETE FROM workspace_memberships WHERE id != '{DEFAULT_MEMBERSHIP_ID}'"))
        if "workspaces" in table_names:
            conn.execute(sa.text(f"DELETE FROM workspaces WHERE id != '{DEFAULT_WORKSPACE_ID}'"))
        if "users" in table_names:
            conn.execute(sa.text(f"DELETE FROM users WHERE id != '{DEFAULT_SYSTEM_USER_ID}'"))


# -----------------------------------------------------------------------------
# Phase 0 Tests: Migration Safety and Fail-Closed Guards
# -----------------------------------------------------------------------------


def test_fail_closed_migration_guards() -> None:
    """Verify that attempting to configure Alembic against evidencedesk or evidencedesk_eval during tests fails closed."""
    with pytest.raises(RuntimeError, match="CRITICAL SAFETY VIOLATION"):
        get_alembic_config("postgresql+psycopg://user:pass@localhost:5432/evidencedesk")

    with pytest.raises(RuntimeError, match="CRITICAL SAFETY VIOLATION"):
        get_alembic_config("postgresql+psycopg://user:pass@localhost:5432/evidencedesk_eval")


# -----------------------------------------------------------------------------
# Phase 3 Tests: Authentication Foundation Unit Tests
# -----------------------------------------------------------------------------


def test_api_key_crypto_generation_and_hashing() -> None:
    """Verify API key formatting, prefix extraction, SHA-256 hashing, and verification."""
    raw_key, prefix, hashed = generate_api_key(env="test")
    assert raw_key.startswith("ed_test_")
    assert len(prefix) <= 16
    parsed = parse_raw_api_key(raw_key)
    assert parsed is not None
    extracted_prefix, raw_secret = parsed
    assert extracted_prefix == prefix
    assert hash_secret(raw_secret) == hashed
    assert verify_secret(raw_secret, hashed) is True
    assert verify_secret("wrong_secret_value", hashed) is False

    # Invalid key formats
    assert parse_raw_api_key("invalid_key") is None
    assert parse_raw_api_key("") is None
    assert parse_raw_api_key("ed_") is None


def test_permission_matrix_and_effective_scopes() -> None:
    """Verify effective scope calculation via key.scopes ∩ role_permissions(membership.role)."""
    # Owner role ceiling has all scopes
    owner_scopes = get_effective_scopes("owner", ["documents:read", "documents:write", "workspace:admin"])
    assert "workspace:admin" in owner_scopes

    # Admin role cannot have workspace:admin even if requested
    admin_scopes = get_effective_scopes("admin", ["documents:read", "documents:write", "workspace:admin"])
    assert "workspace:admin" not in admin_scopes
    assert "documents:read" in admin_scopes
    assert "documents:write" in admin_scopes

    # Viewer role cannot have write scopes even if requested
    viewer_scopes = get_effective_scopes("viewer", ["documents:read", "documents:write", "qa:answer"])
    assert "documents:write" not in viewer_scopes
    assert "documents:read" in viewer_scopes
    assert "qa:answer" in viewer_scopes


def test_security_context_deletion_policy() -> None:
    """Verify document deletion ownership rules across roles."""
    user_alice = uuid.uuid4()
    user_bob = uuid.uuid4()
    ws_id = uuid.uuid4()

    owner_ctx = SecurityContext(
        user_id=user_alice,
        workspace_id=ws_id,
        role="owner",
        effective_scopes=["documents:delete"],
    )
    admin_ctx = SecurityContext(
        user_id=user_alice,
        workspace_id=ws_id,
        role="admin",
        effective_scopes=["documents:delete"],
    )
    member_ctx = SecurityContext(
        user_id=user_alice,
        workspace_id=ws_id,
        role="member",
        effective_scopes=["documents:delete"],
    )
    viewer_ctx = SecurityContext(
        user_id=user_alice,
        workspace_id=ws_id,
        role="viewer",
        effective_scopes=[],
    )

    # Owner can delete anyone's doc
    assert owner_ctx.can_delete_document(user_alice) is True
    assert owner_ctx.can_delete_document(user_bob) is True

    # Admin can delete anyone's doc
    assert admin_ctx.can_delete_document(user_alice) is True
    assert admin_ctx.can_delete_document(user_bob) is True

    # Member can only delete own doc
    assert member_ctx.can_delete_document(user_alice) is True
    assert member_ctx.can_delete_document(user_bob) is False
    assert member_ctx.can_delete_document(None) is False

    # Viewer cannot delete any doc
    assert viewer_ctx.can_delete_document(user_alice) is False
    assert viewer_ctx.can_delete_document(user_bob) is False


# -----------------------------------------------------------------------------
# Phase 4 Tests: Migration Safety Verification against evidencedesk_test
# -----------------------------------------------------------------------------


def test_phase4_step1_upgrade_from_0006_on_empty_db(pg_test_engine: sa.Engine) -> None:
    """Test 1: Upgrade from 0006 to 0008 on empty database. Verify schema, indexes, seed records."""
    db_url = get_isolated_test_database_url()
    cfg = get_alembic_config(db_url)

    # 1. Ensure starting at 0006
    current = get_current_revision(pg_test_engine)
    if current != "0006_add_chunks_full_text_search":
        alembic.command.downgrade(cfg, "0006_add_chunks_full_text_search")

    clean_tables(pg_test_engine)

    # 2. Upgrade to 0008
    alembic.command.upgrade(cfg, "0008_add_workspace_isolation_to_documents_and_chunks")
    assert get_current_revision(pg_test_engine) == "0008_add_workspace_isolation_to_documents_and_chunks"

    # 3. Verify tables exist
    inspector = sa.inspect(pg_test_engine)
    tables = inspector.get_table_names()
    assert "users" in tables
    assert "workspaces" in tables
    assert "workspace_memberships" in tables
    assert "api_keys" in tables

    # 4. Verify columns in documents, chunks, chunk_embeddings
    doc_cols = {c["name"] for c in inspector.get_columns("documents")}
    assert "workspace_id" in doc_cols
    assert "created_by_user_id" in doc_cols

    chunk_cols = {c["name"] for c in inspector.get_columns("chunks")}
    assert "workspace_id" in chunk_cols

    emb_cols = {c["name"] for c in inspector.get_columns("chunk_embeddings")}
    assert "workspace_id" in emb_cols

    # 5. Verify composite indexes exist
    doc_indexes = {idx["name"] for idx in inspector.get_indexes("documents")}
    assert "ix_documents_workspace_status" in doc_indexes

    chunk_indexes = {idx["name"] for idx in inspector.get_indexes("chunks")}
    assert "ix_chunks_workspace_doc" in chunk_indexes

    emb_indexes = {idx["name"] for idx in inspector.get_indexes("chunk_embeddings")}
    assert "ix_chunk_embeddings_workspace_model" in emb_indexes

    # 6. Verify seeded records
    with pg_test_engine.connect() as conn:
        user_row = conn.execute(
            sa.text(f"SELECT email, is_superuser FROM users WHERE id = '{DEFAULT_SYSTEM_USER_ID}'")
        ).mappings().one()
        assert user_row["email"] == "system@evidencedesk.internal"
        assert user_row["is_superuser"] is True

        ws_row = conn.execute(
            sa.text(f"SELECT slug, name FROM workspaces WHERE id = '{DEFAULT_WORKSPACE_ID}'")
        ).mappings().one()
        assert ws_row["slug"] == "default"
        assert ws_row["name"] == "Default Workspace"

        member_row = conn.execute(
            sa.text(
                f"SELECT role, is_active FROM workspace_memberships "
                f"WHERE workspace_id = '{DEFAULT_WORKSPACE_ID}' AND user_id = '{DEFAULT_SYSTEM_USER_ID}'"
            )
        ).mappings().one()
        assert member_row["role"] == "owner"
        assert member_row["is_active"] is True


def test_phase4_step2_migration_with_legacy_data_backfill(pg_test_engine: sa.Engine) -> None:
    """Test 2: Insert legacy 0006 data, upgrade to 0008, verify backfill and NOT NULL enforcement."""
    db_url = get_isolated_test_database_url()
    cfg = get_alembic_config(db_url)

    # 1. Downgrade to 0006
    alembic.command.downgrade(cfg, "0006_add_chunks_full_text_search")
    assert get_current_revision(pg_test_engine) == "0006_add_chunks_full_text_search"

    # 2. Insert legacy document, chunk, embedding at 0006
    legacy_doc_id = uuid.uuid4()
    legacy_chunk_id = uuid.uuid4()
    legacy_emb_id = uuid.uuid4()

    with pg_test_engine.connect() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO documents (id, original_filename, content_type, size_bytes, sha256, storage_key, status) "
                "VALUES (:id, 'legacy.md', 'text/markdown', 128, 'a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b1', 'legacy_key', 'ready')"
            ),
            {"id": legacy_doc_id},
        )
        conn.execute(
            sa.text(
                "INSERT INTO chunks (id, document_id, chunk_index, text, token_count, character_count, start_char_offset, end_char_offset) "
                "VALUES (:id, :doc_id, 0, 'Legacy chunk text', 4, 17, 0, 17)"
            ),
            {"id": legacy_chunk_id, "doc_id": legacy_doc_id},
        )
        # 384 zero vector representation for pgvector
        zero_vec = str([0.0] * 384)
        conn.execute(
            sa.text(
                "INSERT INTO chunk_embeddings (id, chunk_id, document_id, model_id, dimension, embedding) "
                f"VALUES (:id, :chunk_id, :doc_id, 'bge-small', 384, '{zero_vec}')"
            ),
            {"id": legacy_emb_id, "chunk_id": legacy_chunk_id, "doc_id": legacy_doc_id},
        )

    # 3. Upgrade to 0008
    alembic.command.upgrade(cfg, "0008_add_workspace_isolation_to_documents_and_chunks")
    assert get_current_revision(pg_test_engine) == "0008_add_workspace_isolation_to_documents_and_chunks"

    # 4. Verify backfill assigned Default Workspace
    with pg_test_engine.connect() as conn:
        doc_ws = conn.execute(
            sa.text(f"SELECT workspace_id FROM documents WHERE id = '{legacy_doc_id}'")
        ).scalar()
        assert doc_ws == DEFAULT_WORKSPACE_ID

        chunk_ws = conn.execute(
            sa.text(f"SELECT workspace_id FROM chunks WHERE id = '{legacy_chunk_id}'")
        ).scalar()
        assert chunk_ws == DEFAULT_WORKSPACE_ID

        emb_ws = conn.execute(
            sa.text(f"SELECT workspace_id FROM chunk_embeddings WHERE id = '{legacy_emb_id}'")
        ).scalar()
        assert emb_ws == DEFAULT_WORKSPACE_ID

        # 5. Verify NOT NULL constraint rejects null workspace_id
        with pytest.raises(IntegrityError):
            conn.execute(
                sa.text(
                    "INSERT INTO documents (id, original_filename, content_type, size_bytes, sha256, storage_key, status, workspace_id) "
                    "VALUES (:id, 'null_ws.md', 'text/markdown', 10, 'a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b2', 'key_null', 'ready', NULL)"
                ),
                {"id": uuid.uuid4()},
            )

    # Clean up test rows
    clean_tables(pg_test_engine)


def test_phase4_step3_constraint_verification(pg_test_engine: sa.Engine) -> None:
    """Test 3: Verify unique workspace slug, unique user email, unique membership, and role check constraint."""
    # Ensure at 0008
    current = get_current_revision(pg_test_engine)
    if current != "0008_add_workspace_isolation_to_documents_and_chunks":
        cfg = get_alembic_config(get_isolated_test_database_url())
        alembic.command.upgrade(cfg, "0008_add_workspace_isolation_to_documents_and_chunks")

    with pg_test_engine.connect() as conn:
        # 1. Unique workspace slug
        with pytest.raises(IntegrityError):
            conn.execute(
                sa.text(
                    "INSERT INTO workspaces (id, name, slug) "
                    "VALUES (:id, 'Duplicate Slug Workspace', 'default')"
                ),
                {"id": uuid.uuid4()},
            )

        # 2. Unique user email
        with pytest.raises(IntegrityError):
            conn.execute(
                sa.text(
                    "INSERT INTO users (id, email, display_name) "
                    "VALUES (:id, 'system@evidencedesk.internal', 'Duplicate Admin')"
                ),
                {"id": uuid.uuid4()},
            )

        # 3. Unique membership (workspace_id, user_id)
        with pytest.raises(IntegrityError):
            conn.execute(
                sa.text(
                    "INSERT INTO workspace_memberships (id, workspace_id, user_id, role) "
                    "VALUES (:id, :ws_id, :user_id, 'member')"
                ),
                {
                    "id": uuid.uuid4(),
                    "ws_id": DEFAULT_WORKSPACE_ID,
                    "user_id": DEFAULT_SYSTEM_USER_ID,
                },
            )

        # 4. Role check constraint rejects invalid role
        test_user_id = uuid.uuid4()
        conn.execute(
            sa.text("INSERT INTO users (id, email, display_name) VALUES (:id, 'tester@example.com', 'Tester')"),
            {"id": test_user_id},
        )
        with pytest.raises(IntegrityError):
            conn.execute(
                sa.text(
                    "INSERT INTO workspace_memberships (id, workspace_id, user_id, role) "
                    "VALUES (:id, :ws_id, :user_id, 'invalid_role')"
                ),
                {
                    "id": uuid.uuid4(),
                    "ws_id": DEFAULT_WORKSPACE_ID,
                    "user_id": test_user_id,
                },
            )


def test_phase4_step4_database_enforced_relationship_integrity(pg_test_engine: sa.Engine) -> None:
    """Test 4: Database-level composite foreign key rejection of cross-workspace child records."""
    ws_tenant_b = uuid.uuid4()
    doc_in_default = uuid.uuid4()
    chunk_in_default = uuid.uuid4()
    zero_vec = str([0.0] * 384)

    with pg_test_engine.connect() as conn:
        # Create second workspace (Tenant B)
        conn.execute(
            sa.text("INSERT INTO workspaces (id, name, slug) VALUES (:id, 'Tenant B Workspace', 'tenant-b')"),
            {"id": ws_tenant_b},
        )

        # Create Document in Default Workspace
        conn.execute(
            sa.text(
                "INSERT INTO documents (id, original_filename, content_type, size_bytes, sha256, storage_key, status, workspace_id) "
                "VALUES (:id, 'doc_default.md', 'text/markdown', 100, 'a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b3', 'doc_def_key', 'ready', :ws_id)"
            ),
            {"id": doc_in_default, "ws_id": DEFAULT_WORKSPACE_ID},
        )

        # ATTEMPT 1: Insert Chunk pointing to Document in Default Workspace, but chunk.workspace_id = Tenant B
        # Must be rejected by fk_chunks_document_workspace!
        with pytest.raises(IntegrityError) as exc_chunk:
            conn.execute(
                sa.text(
                    "INSERT INTO chunks (id, document_id, chunk_index, text, token_count, character_count, start_char_offset, end_char_offset, workspace_id) "
                    "VALUES (:id, :doc_id, 0, 'Cross-workspace chunk', 4, 21, 0, 21, :ws_id)"
                ),
                {
                    "id": uuid.uuid4(),
                    "doc_id": doc_in_default,
                    "ws_id": ws_tenant_b,
                },
            )
        assert "fk_chunks_document_workspace" in str(exc_chunk.value).lower()

        # Insert valid chunk in Default Workspace
        conn.execute(
            sa.text(
                "INSERT INTO chunks (id, document_id, chunk_index, text, token_count, character_count, start_char_offset, end_char_offset, workspace_id) "
                "VALUES (:id, :doc_id, 0, 'Valid chunk in default', 4, 22, 0, 22, :ws_id)"
            ),
            {
                "id": chunk_in_default,
                "doc_id": doc_in_default,
                "ws_id": DEFAULT_WORKSPACE_ID,
            },
        )

        # ATTEMPT 2: Insert Embedding pointing to Chunk in Default Workspace, but embedding.workspace_id = Tenant B
        # Must be rejected by fk_chunk_embeddings_chunk_workspace or fk_chunk_embeddings_document_workspace!
        with pytest.raises(IntegrityError) as exc_emb:
            conn.execute(
                sa.text(
                    "INSERT INTO chunk_embeddings (id, chunk_id, document_id, model_id, dimension, embedding, workspace_id) "
                    f"VALUES (:id, :chunk_id, :doc_id, 'bge-small', 384, '{zero_vec}', :ws_id)"
                ),
                {
                    "id": uuid.uuid4(),
                    "chunk_id": chunk_in_default,
                    "doc_id": doc_in_default,
                    "ws_id": ws_tenant_b,
                },
            )
        err_msg = str(exc_emb.value).lower()
        assert "fk_chunk_embeddings_chunk_workspace" in err_msg or "fk_chunk_embeddings_document_workspace" in err_msg

        # Insert valid embedding with matching workspace_id
        valid_emb_id = uuid.uuid4()
        conn.execute(
            sa.text(
                "INSERT INTO chunk_embeddings (id, chunk_id, document_id, model_id, dimension, embedding, workspace_id) "
                f"VALUES (:id, :chunk_id, :doc_id, 'bge-small', 384, '{zero_vec}', :ws_id)"
            ),
            {
                "id": valid_emb_id,
                "chunk_id": chunk_in_default,
                "doc_id": doc_in_default,
                "ws_id": DEFAULT_WORKSPACE_ID,
            },
        )

    clean_tables(pg_test_engine)


def test_phase4_step5_downgrade_safety(pg_test_engine: sa.Engine) -> None:
    """Test 5: Downgrade from 0008 to 0007 to 0006. Verify clean artifact removal and 0006 usability."""
    db_url = get_isolated_test_database_url()
    cfg = get_alembic_config(db_url)

    # 1. Downgrade to 0007
    alembic.command.downgrade(cfg, "0007_create_identity_and_tenancy_tables")
    assert get_current_revision(pg_test_engine) == "0007_create_identity_and_tenancy_tables"

    inspector = sa.inspect(pg_test_engine)
    doc_cols = {c["name"] for c in inspector.get_columns("documents")}
    assert "workspace_id" not in doc_cols
    assert "created_by_user_id" not in doc_cols

    chunk_cols = {c["name"] for c in inspector.get_columns("chunks")}
    assert "workspace_id" not in chunk_cols

    emb_cols = {c["name"] for c in inspector.get_columns("chunk_embeddings")}
    assert "workspace_id" not in emb_cols

    # 2. Downgrade to 0006
    alembic.command.downgrade(cfg, "0006_add_chunks_full_text_search")
    assert get_current_revision(pg_test_engine) == "0006_add_chunks_full_text_search"

    inspector = sa.inspect(pg_test_engine)
    tables = inspector.get_table_names()
    assert "users" not in tables
    assert "workspaces" not in tables
    assert "workspace_memberships" not in tables
    assert "api_keys" not in tables

    # 3. Verify clean 0006 database usability (insert doc, chunk, embedding at 0006)
    test_doc_id = uuid.uuid4()
    test_chunk_id = uuid.uuid4()
    with pg_test_engine.connect() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO documents (id, original_filename, content_type, size_bytes, sha256, storage_key, status) "
                "VALUES (:id, 'downgraded_test.md', 'text/markdown', 50, 'a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b1c2d3e4f5a4b4', 'down_key', 'ready')"
            ),
            {"id": test_doc_id},
        )
        conn.execute(
            sa.text(
                "INSERT INTO chunks (id, document_id, chunk_index, text, token_count, character_count, start_char_offset, end_char_offset) "
                "VALUES (:id, :doc_id, 0, 'Downgraded chunk', 3, 16, 0, 16)"
            ),
            {"id": test_chunk_id, "doc_id": test_doc_id},
        )
        count = conn.execute(sa.text(f"SELECT count(*) FROM chunks WHERE document_id = '{test_doc_id}'")).scalar()
        assert count == 1

        # Clean up
        conn.execute(sa.text(f"DELETE FROM chunks WHERE id = '{test_chunk_id}'"))
        conn.execute(sa.text(f"DELETE FROM documents WHERE id = '{test_doc_id}'"))


def test_phase3_authentication_service_live(pg_test_engine: sa.Engine) -> None:
    """Test Phase 3 API key authentication service end-to-end with active database models."""
    db_url = get_isolated_test_database_url()
    cfg = get_alembic_config(db_url)

    # Upgrade to 0008 to have identity tables
    alembic.command.upgrade(cfg, "0008_add_workspace_isolation_to_documents_and_chunks")

    session_factory = sessionmaker(bind=pg_test_engine)
    db: Session = session_factory()

    try:
        user_id = uuid.uuid4()
        ws_id = uuid.uuid4()
        mem_id = uuid.uuid4()
        api_key_id = uuid.uuid4()

        # Create user, workspace, and membership
        with pg_test_engine.connect() as conn:
            conn.execute(
                sa.text("INSERT INTO users (id, email, display_name, is_active) VALUES (:id, 'auth_test@example.com', 'Auth Tester', true)"),
                {"id": user_id},
            )
            conn.execute(
                sa.text("INSERT INTO workspaces (id, name, slug, is_active) VALUES (:id, 'Auth Workspace', 'auth-ws', true)"),
                {"id": ws_id},
            )
            conn.execute(
                sa.text(
                    "INSERT INTO workspace_memberships (id, workspace_id, user_id, role, is_active) "
                    "VALUES (:id, :ws_id, :user_id, 'member', true)"
                ),
                {"id": mem_id, "ws_id": ws_id, "user_id": user_id},
            )

        # Generate key
        raw_key, prefix, hashed = generate_api_key(env="test")

        with pg_test_engine.connect() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO api_keys (id, key_prefix, hashed_secret, name, user_id, workspace_id, scopes, is_active) "
                    "VALUES (:id, :prefix, :hashed, 'Test Auth Key', :user_id, :ws_id, '[\"documents:read\", \"documents:write\", \"workspace:admin\"]', true)"
                ),
                {
                    "id": api_key_id,
                    "prefix": prefix,
                    "hashed": hashed,
                    "user_id": user_id,
                    "ws_id": ws_id,
                },
            )

        # 1. Authenticate with valid key
        sec_ctx = authenticate_api_key(db, raw_key)
        assert sec_ctx.user_id == user_id
        assert sec_ctx.workspace_id == ws_id
        assert sec_ctx.role == "member"
        # Member role ceiling does not have workspace:admin
        assert "workspace:admin" not in sec_ctx.effective_scopes
        assert "documents:read" in sec_ctx.effective_scopes
        assert "documents:write" in sec_ctx.effective_scopes

        # 2. Authenticate with corrupted secret token
        parts = raw_key.rsplit("_", 1)
        bad_key = f"{parts[0]}_wrongsecretpart1234567890abcdefghijk"
        with pytest.raises(AuthenticationError):
            authenticate_api_key(db, bad_key)

        # 3. Inactive key rejected
        with pg_test_engine.connect() as conn:
            conn.execute(sa.text(f"UPDATE api_keys SET is_active = false WHERE id = '{api_key_id}'"))
        with pytest.raises(AuthenticationError, match="Invalid or inactive"):
            authenticate_api_key(db, raw_key)
        with pg_test_engine.connect() as conn:
            conn.execute(sa.text(f"UPDATE api_keys SET is_active = true WHERE id = '{api_key_id}'"))

        # 4. Expired key rejected
        past_time = datetime.now(timezone.utc) - timedelta(days=1)
        with pg_test_engine.connect() as conn:
            conn.execute(
                sa.text("UPDATE api_keys SET expires_at = :past WHERE id = :id"),
                {"past": past_time, "id": api_key_id},
            )
        with pytest.raises(AuthenticationError, match="expired"):
            authenticate_api_key(db, raw_key)
        with pg_test_engine.connect() as conn:
            conn.execute(
                sa.text("UPDATE api_keys SET expires_at = NULL WHERE id = :id"),
                {"id": api_key_id},
            )

        # 5. Revoked / inactive membership immediately invalidates key
        with pg_test_engine.connect() as conn:
            conn.execute(sa.text(f"UPDATE workspace_memberships SET is_active = false WHERE id = '{mem_id}'"))
        with pytest.raises(AuthenticationError, match="membership is inactive or revoked"):
            authenticate_api_key(db, raw_key)

    finally:
        db.close()
        clean_tables(pg_test_engine)
