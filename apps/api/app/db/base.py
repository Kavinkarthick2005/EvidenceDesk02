"""SQLAlchemy declarative base for EvidenceDesk persistence models."""

import uuid
import sqlalchemy as sa
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.types import UUID

DEFAULT_SYSTEM_USER_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")
DEFAULT_WORKSPACE_ID = uuid.UUID("00000000-0000-0000-0000-000000000002")


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""

    pass


@compiles(UUID, "sqlite")
def _compile_uuid_sqlite(type_: UUID, compiler: sa.sql.compiler.SQLCompiler, **kw: object) -> str:
    """Render UUID as VARCHAR(36) in SQLite so text affinity prevents integer truncation."""
    return "VARCHAR(36)"


@sa.event.listens_for(Base.metadata, "after_create")
def _seed_defaults_on_create(target: sa.MetaData, connection: sa.Connection, **kw: object) -> None:
    """Seed system user and default workspace when schema is created via metadata.create_all."""
    if "users" in target.tables and "workspaces" in target.tables:
        users_t = target.tables["users"]
        ws_t = target.tables["workspaces"]

        existing_user = connection.execute(
            users_t.select().where(users_t.c.id == DEFAULT_SYSTEM_USER_ID)
        ).scalar()
        if existing_user is None:
            connection.execute(
                users_t.insert().values(
                    id=DEFAULT_SYSTEM_USER_ID,
                    email="system@evidencedesk.internal",
                    display_name="System Administrator",
                    is_active=True,
                    is_superuser=True,
                )
            )

        existing_ws = connection.execute(
            ws_t.select().where(ws_t.c.id == DEFAULT_WORKSPACE_ID)
        ).scalar()
        if existing_ws is None:
            connection.execute(
                ws_t.insert().values(
                    id=DEFAULT_WORKSPACE_ID,
                    slug="default",
                    name="Default Workspace",
                    is_active=True,
                    created_by_user_id=DEFAULT_SYSTEM_USER_ID,
                )
            )
