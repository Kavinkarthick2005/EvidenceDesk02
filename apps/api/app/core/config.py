"""Application configuration using Pydantic Settings."""

from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url




def get_default_env_file() -> Path | None:
    """Resolve the .env file path deterministically based on repository structure.

    Order of precedence for file resolution:
    1. An explicit file path provided via the ENV_FILE environment variable, if set.
    2. The repository root `.env` file (located 4 parent directories above this module).
    3. The service root `.env` file (`apps/api/.env`, located 2 parent directories above this module).

    Returns None if no candidate .env file exists on disk.
    """
    explicit_path = os.getenv("ENV_FILE")
    if explicit_path:
        candidate = Path(explicit_path).resolve()
        return candidate if candidate.is_file() else None

    try:
        repo_root = Path(__file__).resolve().parents[4]
        repo_env = repo_root / ".env"
        if repo_env.is_file():
            return repo_env

        api_env = Path(__file__).resolve().parents[2] / ".env"
        if api_env.is_file():
            return api_env
    except IndexError:
        pass

    return None


class Settings(BaseSettings):
    """Core settings for EvidenceDesk API service.

    Reads from environment variables and an optional .env file.
    Resolution of .env files is deterministic and independent of the working directory.
    Extra variables from future milestones are safely ignored.
    """

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "EvidenceDesk"
    APP_ENV: str = "development"
    APP_LOG_LEVEL: str = "INFO"
    API_HOST: str = "127.0.0.1"
    API_PORT: int = 8000
    VERSION: str = "0.1.0"

    # PostgreSQL Configuration
    POSTGRES_DB: str = "evidencedesk"
    POSTGRES_USER: str = "evidencedesk"
    POSTGRES_PASSWORD: str = "replace_with_a_local_secret"
    POSTGRES_HOST: str = "127.0.0.1"
    POSTGRES_PORT: int = 5432
    DATABASE_URL: str | None = None
    MIGRATION_DATABASE_URL: str | None = None
    EXPECTED_ALEMBIC_REVISION: str | None = None

    # Observability & Metrics
    LOG_FORMAT: str = "auto"
    METRICS_ENABLED: bool = True
    METRICS_ENDPOINT_ENABLED: bool | None = None
    METRICS_QUEUE_CACHE_TTL_SECONDS: float = Field(
        default=5.0,
        ge=0.0,
        le=300.0,
        description="Cache TTL in seconds for PostgreSQL queue depth & storage usage metric snapshots.",
    )

    # Document storage configuration
    DOCUMENT_STORAGE_PATH: str = "./data/documents"
    MAX_UPLOAD_SIZE_MB: int = 25

    # Ingestion job lifecycle & durable worker subsystem (per-process worker pool)
    INGESTION_STALE_RECOVERY_ENABLED: bool = True
    INGESTION_LEASE_TIMEOUT_SECONDS: float = Field(
        default=600.0,
        gt=0.0,
        description="Legacy fallback lease timeout in seconds for pre-queue PROCESSING documents.",
    )
    INGESTION_WORKER_ENABLED: bool = True
    INGESTION_WORKER_CONCURRENCY: int = Field(
        default=2,
        ge=1,
        le=32,
        description="Per-process bounded threadpool size for background document ingestion.",
    )
    INGESTION_POLL_INTERVAL_SECONDS: float = Field(
        default=0.25,
        gt=0.0,
        le=60.0,
        description="Maximum poll sleep interval for discovering committed ingestion jobs.",
    )
    INGESTION_LEASE_SECONDS: float = Field(
        default=60.0,
        gt=0.0,
        le=3600.0,
        description="Authoritative durable job lease duration in seconds.",
    )
    INGESTION_HEARTBEAT_INTERVAL_SECONDS: float = Field(
        default=15.0,
        gt=0.0,
        le=1800.0,
        description="Worker heartbeat renewal interval in seconds (must be strictly < INGESTION_LEASE_SECONDS).",
    )
    INGESTION_MAX_ATTEMPTS: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Default maximum attempts per durable ingestion job.",
    )
    INGESTION_RETRY_BASE_DELAY_SECONDS: float = Field(
        default=2.0,
        gt=0.0,
        le=3600.0,
        description="Initial exponential backoff delay in seconds for transient ingestion failures.",
    )
    INGESTION_RETRY_MAX_DELAY_SECONDS: float = Field(
        default=60.0,
        gt=0.0,
        le=86400.0,
        description="Maximum exponential backoff delay cap in seconds.",
    )
    INGESTION_REAPER_INTERVAL_SECONDS: float = Field(
        default=15.0,
        gt=0.0,
        le=3600.0,
        description="Periodic expired-lease recovery sweep interval in seconds.",
    )
    INGESTION_SHUTDOWN_GRACE_SECONDS: float = Field(
        default=15.0,
        ge=0.1,
        le=300.0,
        description="Bounded graceful drain timeout for active ingestion workers during shutdown.",
    )
    INGESTION_MAX_PENDING_JOBS_PER_WORKSPACE: int = Field(
        default=100,
        ge=1,
        le=10000,
        description="Maximum concurrent pending/running ingestion jobs permitted per workspace.",
    )
    INGESTION_MAX_PENDING_JOBS_GLOBAL: int = Field(
        default=500,
        ge=1,
        le=100000,
        description="Maximum concurrent pending/running ingestion jobs permitted system-wide.",
    )
    INGESTION_ORPHAN_MIN_AGE_SECONDS: float = Field(
        default=3600.0,
        ge=60.0,
        description="Minimum file age before unreferenced managed storage files qualify for orphan cleanup.",
    )

    # Embedding configuration
    EMBEDDING_PROVIDER: str = "mock"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION: int = 384
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_NUM_THREADS: int | None = None

    # Retrieval and fusion configuration
    RETRIEVAL_STRATEGY: str = "dense_only"
    RETRIEVAL_TOP_K: int = 5
    RRF_K: int = 60
    RRF_DENSE_WEIGHT: float = 1.0
    RRF_LEXICAL_WEIGHT: float = 1.0

    # Reranking configuration (disabled by default)
    RERANKER_ENABLED: bool = False
    RERANKER_PROVIDER: str = "none"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_TOP_N: int = 5
    RERANKER_MAX_CANDIDATES: int = 50
    RERANKER_BATCH_SIZE: int = 16
    RERANKER_FUSION_ALPHA: float | None = None
    RERANKER_ABSTENTION_THRESHOLD: float | None = None

    # Generation configuration
    GENERATION_PROVIDER: str = "mock"
    GENERATION_MODEL: str = "mock-generator-v1"
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        min_length=1,
        description="Local Ollama daemon base URL.",
    )
    OLLAMA_TIMEOUT_SECONDS: float = Field(
        default=60.0,
        gt=0.0,
        description="Ollama HTTP read/inference timeout in seconds.",
    )
    OLLAMA_CONNECT_TIMEOUT_SECONDS: float = Field(
        default=5.0,
        gt=0.0,
        le=60.0,
        description="Ollama TCP/TLS connection establishment timeout in seconds.",
    )
    OLLAMA_KEEP_ALIVE: str | None = Field(
        default=None,
        description="Optional keep_alive parameter for Ollama model memory caching (e.g. '5m').",
    )
    OLLAMA_NUM_CTX: int | None = Field(
        default=4096,
        ge=512,
        le=262144,
        description="Runtime context window size sent to Ollama options.num_ctx.",
    )
    OLLAMA_NUM_PREDICT: int | None = Field(
        default=512,
        ge=64,
        le=8192,
        description="Maximum generated token budget sent to Ollama options.num_predict.",
    )

    # Resource Protection: Rate Limiting, Bounded Generation, DB/Upload/Storage Caps
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_PREAUTH_RPM: int = Field(default=120, ge=1, le=10000)
    RATE_LIMIT_HEALTH_RPM: int = Field(default=300, ge=1, le=20000)
    RATE_LIMIT_API_RPM: int = Field(default=120, ge=1, le=10000)
    RATE_LIMIT_QA_RPM: int = Field(default=20, ge=1, le=2000)
    RATE_LIMIT_UPLOAD_RPM: int = Field(default=30, ge=1, le=2000)
    RATE_LIMIT_ADMIN_RPM: int = Field(default=60, ge=1, le=5000)
    RATE_LIMIT_WORKSPACE_MULTIPLIER: float = Field(default=2.0, ge=1.0, le=20.0)
    RATE_LIMIT_MAX_BUCKETS: int = Field(default=10000, ge=16, le=500000)
    TRUSTED_PROXY_CIDRS: list[str] = Field(default_factory=list)

    MAX_CONCURRENT_GENERATIONS: int = Field(default=2, ge=1, le=32)
    MAX_PENDING_GENERATIONS: int = Field(default=8, ge=0, le=256)
    GENERATION_ADMISSION_TIMEOUT_SECONDS: float = Field(default=5.0, gt=0.0, le=120.0)
    QA_OVERALL_TIMEOUT_SECONDS: float = Field(default=75.0, gt=0.0, le=600.0)

    DB_POOL_CHECKOUT_TIMEOUT_SECONDS: float = Field(default=10.0, gt=0.0, le=120.0)
    DB_STATEMENT_TIMEOUT_MS: int = Field(default=10000, ge=100, le=300000)
    INGESTION_STATEMENT_TIMEOUT_MS: int = Field(default=60000, ge=1000, le=600000)

    MAX_EXTRACTED_TEXT_CHARS: int = Field(default=2_000_000, ge=1000, le=50_000_000)
    MAX_PDF_PAGES: int = Field(default=500, ge=1, le=10000)
    MAX_DOCUMENT_CHUNKS: int = Field(default=2000, ge=1, le=50000)
    MIN_FREE_DISK_MB: int = Field(default=256, ge=0, le=1_000_000)

    INGESTION_ORPHAN_RECONCILE_ENABLED: bool = True
    INGESTION_ORPHAN_RECONCILE_INTERVAL_SECONDS: float = Field(default=3600.0, gt=1.0, le=86400.0)
    INGESTION_ORPHAN_RECONCILE_BATCH_LIMIT: int = Field(default=100, ge=1, le=5000)

    # API Security and Access Control
    AUTH_ENABLED: bool | None = Field(
        default=None,
        description="Explicit flag to enforce API authentication. Defaults to True in production and False in development.",
    )
    AUTH_MODE: str = Field(
        default="auto",
        description="Authentication mode: 'auto', 'database' (DB-backed keys only), or 'legacy_static'.",
    )
    ALLOW_LEGACY_STATIC_KEYS: bool | None = Field(
        default=None,
        description="Explicitly permit legacy static API_KEY/ADMIN_API_KEY authentication. Disabled in production by default.",
    )
    API_KEY: str | None = Field(
        default=None,
        repr=False,
        description="Legacy client API key for accessing document and QA endpoints in non-production environments.",
    )
    ADMIN_API_KEY: str | None = Field(
        default=None,
        repr=False,
        description="Legacy administrative API key for evaluation endpoints in non-production environments.",
    )
    MAX_API_KEY_TTL_DAYS: int = Field(
        default=365,
        ge=1,
        le=3650,
        description="Maximum permitted lifetime in days for newly issued or rotated expiring API keys.",
    )
    MAX_ROTATION_GRACE_SECONDS: int = Field(
        default=3600,
        ge=0,
        le=86400,
        description="Maximum permitted overlap grace window in seconds when rotating an API key.",
    )

    # CORS Configuration
    CORS_ALLOWED_ORIGINS: list[str] = Field(
        default=["http://localhost:3000", "http://127.0.0.1:3000"],
        description="List of allowed origins for Cross-Origin Resource Sharing (CORS).",
    )

    @property
    def auth_is_active(self) -> bool:
        """Resolve whether API authentication is active.

        Defaults to True in production environments to fail closed against
        unauthenticated public access. In development and test, defaults to
        False unless AUTH_ENABLED is explicitly True, AUTH_MODE='database',
        or an API key is provided.
        """
        if self.AUTH_ENABLED is not None:
            return self.AUTH_ENABLED
        if self.APP_ENV.lower() == "production":
            return True
        if self.AUTH_MODE.lower().strip() == "database":
            return True
        return bool(self.API_KEY or self.ADMIN_API_KEY)

    @property
    def legacy_static_auth_enabled(self) -> bool:
        """Resolve whether legacy static API_KEY / ADMIN_API_KEY credentials are accepted.

        Disabled in production by default and always disabled when AUTH_MODE='database'.
        """
        mode = self.AUTH_MODE.lower().strip()
        if mode == "database":
            return False
        if self.ALLOW_LEGACY_STATIC_KEYS is not None:
            return self.ALLOW_LEGACY_STATIC_KEYS
        if self.APP_ENV.lower() == "production":
            return False
        return bool(self.API_KEY or self.ADMIN_API_KEY)

    @model_validator(mode="after")
    def validate_security_configuration(self) -> Self:
        """Enforce strict production security containment and key hygiene.

        Supports DB-backed authentication in production (AUTH_MODE='database' or
        ALLOW_LEGACY_STATIC_KEYS=False) without requiring legacy static keys, while
        failing closed when production auth is misconfigured.
        """
        is_prod = self.APP_ENV.lower() == "production"
        mode = self.AUTH_MODE.lower().strip()
        if mode not in ("auto", "database", "legacy_static"):
            raise ValueError(
                f"Invalid AUTH_MODE '{self.AUTH_MODE}'. Must be 'auto', 'database', or 'legacy_static'."
            )

        if is_prod and self.AUTH_ENABLED is False:
            raise ValueError(
                "Unsafe production configuration: AUTH_ENABLED cannot be disabled when APP_ENV is 'production'."
            )

        db_only_mode = mode == "database" or self.ALLOW_LEGACY_STATIC_KEYS is False
        if mode == "legacy_static" and self.ALLOW_LEGACY_STATIC_KEYS is False:
            raise ValueError(
                "Conflicting security configuration: AUTH_MODE='legacy_static' cannot be combined with ALLOW_LEGACY_STATIC_KEYS=False."
            )

        if (is_prod or (self.AUTH_ENABLED is True)) and not db_only_mode:
            if not self.API_KEY or not self.API_KEY.strip():
                raise ValueError(
                    f"Security configuration error: API_KEY must be provided and non-empty when auth is active (APP_ENV='{self.APP_ENV}')."
                )
            if not self.ADMIN_API_KEY or not self.ADMIN_API_KEY.strip():
                raise ValueError(
                    f"Security configuration error: ADMIN_API_KEY must be provided and non-empty when auth is active (APP_ENV='{self.APP_ENV}')."
                )
            if self.API_KEY.strip() == self.ADMIN_API_KEY.strip():
                raise ValueError(
                    "Security configuration error: ADMIN_API_KEY must be distinct from standard API_KEY."
                )

        if self.INGESTION_HEARTBEAT_INTERVAL_SECONDS >= self.INGESTION_LEASE_SECONDS:
            raise ValueError(
                "Invalid ingestion configuration: INGESTION_HEARTBEAT_INTERVAL_SECONDS must be strictly "
                "less than INGESTION_LEASE_SECONDS."
            )
        if self.INGESTION_RETRY_MAX_DELAY_SECONDS < self.INGESTION_RETRY_BASE_DELAY_SECONDS:
            raise ValueError(
                "Invalid ingestion configuration: INGESTION_RETRY_MAX_DELAY_SECONDS must be >= "
                "INGESTION_RETRY_BASE_DELAY_SECONDS."
            )
        if self.INGESTION_MAX_PENDING_JOBS_GLOBAL < self.INGESTION_MAX_PENDING_JOBS_PER_WORKSPACE:
            raise ValueError(
                "Invalid ingestion configuration: INGESTION_MAX_PENDING_JOBS_GLOBAL must be >= "
                "INGESTION_MAX_PENDING_JOBS_PER_WORKSPACE."
            )

        if is_prod:
            if not self.RATE_LIMIT_ENABLED:
                raise ValueError(
                    "Unsafe production configuration: RATE_LIMIT_ENABLED cannot be disabled in production."
                )
            if self.MIN_FREE_DISK_MB <= 0:
                raise ValueError(
                    "Unsafe production configuration: MIN_FREE_DISK_MB must be > 0 in production."
                )

        if self.TRUSTED_PROXY_CIDRS:
            from app.core.resource_protection import parse_trusted_proxy_cidrs
            try:
                parse_trusted_proxy_cidrs(self.TRUSTED_PROXY_CIDRS)
            except Exception as err:
                raise ValueError(f"Invalid TRUSTED_PROXY_CIDRS entry: {err}") from err

        if is_prod and self.DATABASE_URL:
            try:
                parsed_run = make_url(self.DATABASE_URL)
                run_user = (parsed_run.username or "").strip()
            except Exception as err:
                raise ValueError("Invalid DATABASE_URL format.") from err

            if run_user in {"postgres", "evidencedesk"}:
                raise ValueError(
                    "Unsafe production configuration: runtime DATABASE_URL cannot use administrative role "
                    f"'{run_user}'."
                )
            if not (self.EXPECTED_ALEMBIC_REVISION or "").strip():
                raise ValueError(
                    "Unsafe production configuration: EXPECTED_ALEMBIC_REVISION must be set in production."
                )

            if self.MIGRATION_DATABASE_URL:
                try:
                    mig_user = (make_url(self.MIGRATION_DATABASE_URL).username or "").strip()
                    if run_user and mig_user and run_user == mig_user:
                        raise ValueError(
                            "Unsafe production configuration: DATABASE_URL and MIGRATION_DATABASE_URL must use distinct PostgreSQL roles."
                        )
                except ValueError:
                    raise
                except Exception as err:
                    raise ValueError("Invalid MIGRATION_DATABASE_URL format.") from err

        return self

    @property
    def resolved_document_storage_path(self) -> Path:
        """Resolve DOCUMENT_STORAGE_PATH to an absolute path."""
        path = Path(self.DOCUMENT_STORAGE_PATH)
        if path.is_absolute():
            return path
        try:
            repo_root = Path(__file__).resolve().parents[4]
            return (repo_root / path).resolve()
        except IndexError:
            return path.resolve()

    @model_validator(mode="after")
    def assemble_database_url(self) -> Self:
        """Ensure DATABASE_URL is constructed safely with URL encoding if not provided."""
        if not self.DATABASE_URL:
            url = URL.create(
                drivername="postgresql+psycopg",
                username=self.POSTGRES_USER,
                password=self.POSTGRES_PASSWORD,
                host=self.POSTGRES_HOST,
                port=self.POSTGRES_PORT,
                database=self.POSTGRES_DB,
            )
            self.DATABASE_URL = url.render_as_string(hide_password=False)
        return self

    @property
    def safe_database_url(self) -> str:
        """Return a sanitized version of DATABASE_URL with the password masked."""
        try:
            return make_url(self.DATABASE_URL).render_as_string(hide_password=True)
        except Exception:
            return "[REDACTED]"

    @property
    def safe_migration_database_url(self) -> str:
        """Return a sanitized version of MIGRATION_DATABASE_URL with the password masked."""
        target = self.MIGRATION_DATABASE_URL or self.DATABASE_URL
        try:
            return make_url(target).render_as_string(hide_password=True)
        except Exception:
            return "[REDACTED]"

    @property
    def resolved_metrics_endpoint_enabled(self) -> bool:
        """Enable GET /metrics in non-production by default; require explicit opt-in in production."""
        if self.METRICS_ENDPOINT_ENABLED is not None:
            return self.METRICS_ENDPOINT_ENABLED
        return self.APP_ENV.lower().strip() != "production"

    @property
    def resolved_migration_database_url(self) -> str:
        """Resolve explicit migration URL, forbidding runtime-credential fallback in production."""
        if self.MIGRATION_DATABASE_URL and self.MIGRATION_DATABASE_URL.strip():
            return self.MIGRATION_DATABASE_URL.strip()
        if self.APP_ENV.lower() == "production":
            raise ValueError(
                "Unsafe production configuration: MIGRATION_DATABASE_URL must be explicitly "
                "configured separately from runtime DATABASE_URL."
            )
        assert self.DATABASE_URL is not None
        return self.DATABASE_URL


    def __init__(self, *args: Any, _env_file: Any = ..., **kwargs: Any) -> None:
        if _env_file is ...:
            _env_file = get_default_env_file()
        super().__init__(*args, _env_file=_env_file, **kwargs)



@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

