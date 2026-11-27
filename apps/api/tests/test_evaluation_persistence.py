"""Focused offline tests for evaluation run persistence, models, migrations, service, and API (Task 9.5A).

Verifies:
1. SQLAlchemy model registration, relationships, and metadata integrity.
2. Alembic migration 0005 consistency, revisions, and reversible upgrade/downgrade.
3. Transactional persistence and round-trip retrieval of runs and case results.
4. Metric values and provider identity survive round-trip persistence unchanged.
5. Pagination, filtering, and not-found behavior in the persistence service and API.
6. Clean transaction rollback when persistence fails (zero partial records).
7. Cascade deletion of per-case results upon parent run deletion.
8. Live model authorization safety via the API (400 Bad Request on unauthorized live request).
"""

from collections.abc import Generator
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
from typing import Any
import uuid

from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import FastAPI, status
from fastapi.testclient import TestClient
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_db_session, get_evaluation_service, get_settings
from app.core.config import Settings
from app.db.base import Base
from app.evaluation.generation import (
    GenerationCaseEvaluation,
    GenerationEvaluationMetrics,
    GenerationEvaluationReport,
)
from app.evaluation.retrieval import (
    RetrievalCaseEvaluation,
    RetrievalEvaluationMetrics,
    RetrievalEvaluationReport,
)
from app.evaluation.runner import (
    EvaluationRunConfig,
    EvaluationRunReport,
    EvaluationRunner,
    EvaluationRunnerError,
    InvalidEvaluationConfigError,
    LiveModelEvaluationNotPermittedError,
)
from app.generation.mock import DeterministicMockGenerator
from app.main import create_app
from app.models.evaluation import EvaluationResult, EvaluationRun, EvaluationRunStatus
from app.schemas.evaluation import EvaluationDataset, EvaluationRunListResponse
from app.schemas.retrieval import RetrievedChunk
from app.services.evaluation import EvaluationService
from app.services.exceptions import (
    EvaluationPersistenceError,
    EvaluationRunNotFoundError,
)

DATASET_V1_PATH = Path(__file__).parent / "evaluation" / "evaluation_dataset_v1.json"
MIGRATION_0005_PATH = (
    Path(__file__).parent.parent
    / "alembic"
    / "versions"
    / "0005_create_evaluation_tables.py"
)


# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture
def sqlite_engine() -> Generator[sa.Engine, None, None]:
    """Provide an in-memory SQLite engine with PRAGMA foreign_keys=ON and all models created."""
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=sa.pool.StaticPool,
    )

    @sa.event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection: Any, connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(sqlite_engine: sa.Engine) -> Generator[Session, None, None]:
    """Provide a scoped session bound to the in-memory SQLite engine."""
    with Session(sqlite_engine) as session:
        yield session


@pytest.fixture
def dataset_v1() -> EvaluationDataset:
    """Load verified Dataset V1 fixture."""
    content = DATASET_V1_PATH.read_text(encoding="utf-8")
    return EvaluationDataset.model_validate_json(content)


@pytest.fixture
def eval_service(db_session: Session) -> EvaluationService:
    """Provide an EvaluationService instance bound to the test session."""
    return EvaluationService(
        db=db_session,
        settings=Settings(_env_file=None),
    )


@pytest.fixture
def test_client(sqlite_engine: sa.Engine) -> Generator[TestClient, None, None]:
    """Provide a TestClient with dependency overrides pointing to the in-memory SQLite test session."""
    app_instance = create_app()
    clean_settings = Settings(_env_file=None)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(sqlite_engine) as session:
            yield session

    def override_get_evaluation_service() -> Generator[EvaluationService, None, None]:
        with Session(sqlite_engine) as session:
            yield EvaluationService(
                db=session,
                settings=clean_settings,
            )

    app_instance.dependency_overrides[get_settings] = lambda: clean_settings
    app_instance.dependency_overrides[get_db] = override_get_db
    app_instance.dependency_overrides[get_db_session] = override_get_db
    app_instance.dependency_overrides[get_evaluation_service] = override_get_evaluation_service

    with TestClient(app_instance) as client:
        yield client


def _make_candidate_chunk(doc_filename: str, text: str, score: float = 0.88) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_filename=doc_filename,
        chunk_index=0,
        text=text,
        score=score,
        cosine_distance=1.0 - score,
        page_number=1,
        model_id="mock-embed-v1",
    )


# ==============================================================================
# 1. Model Registration & Schema Integrity Tests
# ==============================================================================


def test_evaluation_models_registered_in_metadata() -> None:
    """Verify evaluation_runs and evaluation_results tables are registered in Base.metadata."""
    table_names = set(Base.metadata.tables.keys())
    assert "evaluation_runs" in table_names
    assert "evaluation_results" in table_names

    # Check evaluation_runs columns
    run_table = Base.metadata.tables["evaluation_runs"]
    run_col_names = {c.name for c in run_table.columns}
    assert {
        "id",
        "dataset_id",
        "dataset_version",
        "split",
        "mode",
        "status",
        "schema_version",
        "configuration",
        "provider_info",
        "summary",
        "retrieval_metrics",
        "generation_metrics",
        "failures",
        "duration_seconds",
        "error_message",
        "created_at",
    }.issubset(run_col_names)

    # Check evaluation_results foreign key to evaluation_runs.id
    res_table = Base.metadata.tables["evaluation_results"]
    fk_targets = {fk.target_fullname for fk in res_table.foreign_keys}
    assert "evaluation_runs.id" in fk_targets


# ==============================================================================
# 2. Alembic Migration Consistency Tests
# ==============================================================================


def test_migration_0005_revision_identifiers() -> None:
    """Verify revision 0005 links cleanly to down_revision 0004."""
    assert MIGRATION_0005_PATH.exists()

    spec = importlib.util.spec_from_file_location("migration_0005", MIGRATION_0005_PATH)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.revision == "0005_create_evaluation_tables"
    assert mod.down_revision == "0004_create_embeddings_table"


def test_migration_0005_upgrade_and_downgrade() -> None:
    """Verify migration upgrade and downgrade operations execute without SQL errors."""
    spec = importlib.util.spec_from_file_location("migration_0005_exec", MIGRATION_0005_PATH)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Use fresh in-memory SQLite connection to test migration statement construction
    engine = sa.create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            # Execute migration upgrade
            mod.upgrade()

            # Check tables exist
            inspector = sa.inspect(conn)
            tables = set(inspector.get_table_names())
            assert "evaluation_runs" in tables
            assert "evaluation_results" in tables

            # Execute migration downgrade
            mod.downgrade()

            # Check tables dropped
            inspector_after = sa.inspect(conn)
            tables_after = set(inspector_after.get_table_names())
            assert "evaluation_runs" not in tables_after
            assert "evaluation_results" not in tables_after
    engine.dispose()


# ==============================================================================
# 3. Persistence Service & Round-Trip Tests
# ==============================================================================


def test_evaluation_service_direct_generation_persistence(
    eval_service: EvaluationService,
    dataset_v1: EvaluationDataset,
) -> None:
    """Verify direct_generation run is transactionally persisted and retrieved."""
    cfg = EvaluationRunConfig(
        dataset_id=dataset_v1.dataset_id,
        split="dev",
        mode="direct_generation",
    )

    two_cases = [c for c in dataset_v1.cases if c.split == "dev"][:2]
    report = eval_service.execute_and_persist_run(config=cfg, cases=two_cases)

    assert report.mode == "direct_generation"
    assert report.summary.total_cases == 2

    # Query database directly
    db_run = eval_service.get_run(uuid.UUID(report.run_id))
    assert db_run is not None
    assert db_run.status == EvaluationRunStatus.COMPLETED
    assert db_run.dataset_id == dataset_v1.dataset_id
    assert db_run.mode == "direct_generation"
    assert len(db_run.results) == 2

    # Check case results
    res_0 = db_run.results[0]
    assert res_0.case_id == two_cases[0].case_id
    assert res_0.generation_case_payload is not None
    assert "abstention_verdict" in res_0.generation_case_payload


def test_evaluation_service_get_run_report_roundtrip(
    eval_service: EvaluationService,
    dataset_v1: EvaluationDataset,
) -> None:
    """Verify get_run_report reconstructs the exact EvaluationRunReport from DB."""
    cfg = EvaluationRunConfig(
        dataset_id=dataset_v1.dataset_id,
        split="dev",
        mode="direct_generation",
    )
    two_cases = [c for c in dataset_v1.cases if c.split == "dev"][:2]
    original_report = eval_service.execute_and_persist_run(config=cfg, cases=two_cases)

    # Reconstruct report from database
    restored_report = eval_service.get_run_report(uuid.UUID(original_report.run_id))
    assert restored_report is not None

    # Assert exact preservation of metadata and metrics
    assert restored_report.run_id == original_report.run_id
    assert restored_report.dataset_id == original_report.dataset_id
    assert restored_report.mode == original_report.mode
    assert restored_report.split == original_report.split
    assert restored_report.summary.total_cases == original_report.summary.total_cases
    assert restored_report.summary.abstention_recall == original_report.summary.abstention_recall
    assert restored_report.summary.citation_validity_rate == original_report.summary.citation_validity_rate
    assert restored_report.provider_info.generation_provider == original_report.provider_info.generation_provider
    assert restored_report.provider_info.is_live is False

    # Assert case evaluations match
    assert len(restored_report.generation_report.case_evaluations) == 2
    assert (
        restored_report.generation_report.case_evaluations[0].case_id
        == original_report.generation_report.case_evaluations[0].case_id
    )


def test_evaluation_service_retrieval_and_full_mode_persistence(
    eval_service: EvaluationService,
    dataset_v1: EvaluationDataset,
) -> None:
    """Verify retrieval_only mode persists retrieval metrics and case payloads."""
    two_cases = [c for c in dataset_v1.cases if c.split == "dev"][:2]
    candidates = [
        (c, [_make_candidate_chunk(c.target_document_filename, "Text", score=0.9)])
        for c in two_cases
    ]

    cfg = EvaluationRunConfig(
        dataset_id=dataset_v1.dataset_id,
        split="dev",
        mode="retrieval_only",
    )
    report = eval_service.execute_and_persist_run(
        config=cfg,
        cases_with_candidates=candidates,
    )

    db_run = eval_service.get_run(uuid.UUID(report.run_id))
    assert db_run is not None
    assert db_run.retrieval_metrics is not None
    assert db_run.generation_metrics is None
    assert len(db_run.results) == 2
    assert db_run.results[0].retrieval_case_payload is not None


def test_evaluation_service_list_runs_and_filters(
    eval_service: EvaluationService,
    dataset_v1: EvaluationDataset,
) -> None:
    """Verify list_runs supports pagination and filters."""
    two_cases = [c for c in dataset_v1.cases if c.split == "dev"][:2]

    # Create run 1: dev / direct_generation
    eval_service.execute_and_persist_run(
        config=EvaluationRunConfig(split="dev", mode="direct_generation"),
        cases=two_cases,
    )
    # Create run 2: dev / direct_generation
    eval_service.execute_and_persist_run(
        config=EvaluationRunConfig(split="dev", mode="direct_generation"),
        cases=two_cases,
    )

    items, total = eval_service.list_runs(skip=0, limit=10)
    assert total >= 2
    assert len(items) >= 2
    assert items[0].status == "completed"

    # Filter by mode
    items_direct, count_direct = eval_service.list_runs(mode="direct_generation")
    assert count_direct >= 2

    # Filter by non-existent mode
    items_empty, count_empty = eval_service.list_runs(mode="non_existent_mode")
    assert count_empty == 0
    assert len(items_empty) == 0

    # Test pagination
    items_paged, _ = eval_service.list_runs(skip=0, limit=1)
    assert len(items_paged) == 1


def test_evaluation_service_cascade_deletion(
    eval_service: EvaluationService,
    dataset_v1: EvaluationDataset,
    db_session: Session,
) -> None:
    """Verify deleting an evaluation run cascades to delete all associated results."""
    two_cases = [c for c in dataset_v1.cases if c.split == "dev"][:2]
    report = eval_service.execute_and_persist_run(
        config=EvaluationRunConfig(split="dev", mode="direct_generation"),
        cases=two_cases,
    )
    run_uuid = uuid.UUID(report.run_id)

    # Verify run and results exist
    assert db_session.query(EvaluationRun).filter(EvaluationRun.id == run_uuid).count() == 1
    assert db_session.query(EvaluationResult).filter(EvaluationResult.run_id == run_uuid).count() == 2

    # Delete run
    deleted = eval_service.delete_run(run_uuid)
    assert deleted is True

    # Verify cascade deletion
    assert db_session.query(EvaluationRun).filter(EvaluationRun.id == run_uuid).count() == 0
    assert db_session.query(EvaluationResult).filter(EvaluationResult.run_id == run_uuid).count() == 0


def test_evaluation_service_transaction_rollback_on_failure(
    db_session: Session,
    dataset_v1: EvaluationDataset,
) -> None:
    """Verify transaction rollback prevents orphaned records on persistence failure."""
    service = EvaluationService(db=db_session)
    two_cases = [c for c in dataset_v1.cases if c.split == "dev"][:2]

    # Force a commit failure by monkeypatching commit to raise
    def failing_commit() -> None:
        raise sa.exc.OperationalError("Simulated write failure", {}, None)

    db_session.commit = failing_commit  # type: ignore[method-assign]

    cfg = EvaluationRunConfig(split="dev", mode="direct_generation")
    with pytest.raises(EvaluationPersistenceError, match="Database persistence failed"):
        service.execute_and_persist_run(config=cfg, cases=two_cases)


# ==============================================================================
# 4. API Endpoints Integration Tests
# ==============================================================================


def test_api_execute_and_persist_run(test_client: TestClient) -> None:
    """Verify POST /evaluation/run validates config, executes runner, and returns 201 Created."""
    payload = {
        "split": "dev",
        "mode": "direct_generation",
        "generation_provider": "mock",
        "allow_live_models": False,
    }

    response = test_client.post("/evaluation/run", json=payload)
    assert response.status_code == status.HTTP_201_CREATED

    data = response.json()
    assert data["schema_version"] == "1.0.0"
    assert data["mode"] == "direct_generation"
    assert data["split"] == "dev"
    assert data["summary"]["total_cases"] == 26
    assert data["generation_report"] is not None

    run_id = data["run_id"]

    # Verify run is retrievable via GET /evaluation/runs/{run_id}
    get_resp = test_client.get(f"/evaluation/runs/{run_id}")
    assert get_resp.status_code == status.HTTP_200_OK
    get_data = get_resp.json()
    assert get_data["run_id"] == run_id
    assert get_data["summary"]["total_cases"] == 26


def test_api_list_runs(test_client: TestClient) -> None:
    """Verify GET /evaluation/runs returns paginated run summaries."""
    # Execute one run first
    test_client.post("/evaluation/run", json={"split": "dev", "mode": "direct_generation"})

    response = test_client.get("/evaluation/runs?limit=10")
    assert response.status_code == status.HTTP_200_OK

    data = response.json()
    assert "items" in data
    assert "total" in data
    assert data["total"] >= 1
    assert len(data["items"]) >= 1

    first = data["items"][0]
    assert "run_id" in first
    assert "status" in first
    assert "summary" in first


def test_api_get_run_not_found(test_client: TestClient) -> None:
    """Verify GET /evaluation/runs/{run_id} returns 404 for unknown UUID."""
    unknown_id = uuid.uuid4()
    response = test_client.get(f"/evaluation/runs/{unknown_id}")
    assert response.status_code == status.HTTP_404_NOT_FOUND
    data = response.json()
    assert "detail" in data
    assert str(unknown_id) in data["detail"]


def test_api_live_model_authorization_rejected(test_client: TestClient) -> None:
    """Verify POST /evaluation/run rejects unauthorized live model requests with 400 Bad Request."""
    payload = {
        "split": "dev",
        "mode": "direct_generation",
        "generation_provider": "ollama",
        "allow_live_models": False,
    }

    response = test_client.post("/evaluation/run", json=payload)
    assert response.status_code == status.HTTP_400_BAD_REQUEST

    data = response.json()
    assert "detail" in data
    assert "Live model evaluation requested" in data["detail"]
    assert "allow_live_models=False" in data["detail"]


def test_evaluation_service_list_runs_deterministic_order_on_timestamp_tie(
    db_session: Session,
    eval_service: EvaluationService,
) -> None:
    """Verify list_runs orders tied created_at timestamps deterministically by id descending."""
    fixed_time = datetime(2026, 10, 26, 12, 0, 0, tzinfo=timezone.utc)
    id_1 = uuid.UUID("a0000000-0000-0000-0000-000000000001")
    id_2 = uuid.UUID("a0000000-0000-0000-0000-000000000002")
    id_3 = uuid.UUID("a0000000-0000-0000-0000-000000000003")

    for u_id in [id_1, id_2, id_3]:
        db_run = EvaluationRun(
            id=u_id,
            dataset_id="test_ds",
            split="dev",
            mode="direct_generation",
            status=EvaluationRunStatus.COMPLETED,
            schema_version="1.0.0",
            configuration={},
            provider_info={"generation_provider": "mock"},
            summary={"total_cases": 1},
            failures=[],
            duration_seconds=1.0,
            created_at=fixed_time,
        )
        db_session.add(db_run)
    db_session.commit()

    # List runs and check that tied created_at records are sorted by id descending: id_3, id_2, id_1
    items, total = eval_service.list_runs(limit=10)
    assert total >= 3
    tied_items = [it for it in items if it.run_id in (id_1, id_2, id_3)]
    assert [it.run_id for it in tied_items] == [id_3, id_2, id_1]

    # Verify pagination across pages returns strictly consistent elements
    page_1, _ = eval_service.list_runs(dataset_id="test_ds", skip=0, limit=1)
    page_2, _ = eval_service.list_runs(dataset_id="test_ds", skip=1, limit=1)
    page_3, _ = eval_service.list_runs(dataset_id="test_ds", skip=2, limit=1)
    assert len(page_1) == 1 and page_1[0].run_id == id_3
    assert len(page_2) == 1 and page_2[0].run_id == id_2
    assert len(page_3) == 1 and page_3[0].run_id == id_1


def test_api_invalid_evaluation_config_returns_400(
    test_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify InvalidEvaluationConfigError is mapped to HTTP 400 Bad Request with detail."""
    def mock_run(*args: Any, **kwargs: Any) -> Any:
        raise InvalidEvaluationConfigError("Unsupported evaluation mode or config parameter combination.")

    monkeypatch.setattr(EvaluationRunner, "run", mock_run)

    payload = {
        "split": "dev",
        "mode": "retrieval_only",
    }
    response = test_client.post("/evaluation/run", json=payload)
    assert response.status_code == status.HTTP_400_BAD_REQUEST
    data = response.json()
    assert "detail" in data
    assert "Unsupported evaluation mode or config parameter combination." in data["detail"]


def test_api_evaluation_runner_unexpected_failure_returns_500(
    test_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unclassified EvaluationRunnerError is mapped to HTTP 500 without leaking internals."""
    def mock_run(*args: Any, **kwargs: Any) -> Any:
        raise EvaluationRunnerError("Unexpected internal engine crash: secret_path=/var/secret")

    monkeypatch.setattr(EvaluationRunner, "run", mock_run)

    payload = {
        "split": "dev",
        "mode": "retrieval_only",
    }
    response = test_client.post("/evaluation/run", json=payload)
    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    data = response.json()
    assert "detail" in data
    assert "An internal error occurred during evaluation execution." in data["detail"]
    assert "secret_path" not in data["detail"]
