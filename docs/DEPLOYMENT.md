# EvidenceDesk Deployment & Operations Runbook (Stage 9.4)

## 1. Supported Deployment Architecture

EvidenceDesk is a **single-process modular monolith** at Alembic revision `0011_protect_audit_logs`:
- **Database**: PostgreSQL 16 + `pgvector` `0.8.0` (`pgvector/pgvector:0.8.0-pg16`).
- **Backend API & Durable Worker**: FastAPI (`uvicorn --workers 1`) with an in-process durable PostgreSQL `ingestion_jobs` worker (`INGESTION_WORKER_CONCURRENCY=1`).
- **Embeddings**: Local CPU `BAAI/bge-small-en-v1.5` (384 dimensions, offline via `TRANSFORMERS_OFFLINE=1`, `HF_HUB_OFFLINE=1`).
- **Generation**: Host-based Ollama (`qwen3:4b-instruct-2507-q4_K_M`, digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`; `qwen3:4b` retained as fallback).

> **Multi-Replica Limitation**: Rate limiting, generation concurrency (`MAX_CONCURRENT_GENERATIONS=1`), disk reservations, and `INGESTION_WORKER_CONCURRENCY=1` are **process-local**. Do not run multiple `--workers` or multiple API replicas without an approved distributed coordination design.

Two execution paths are supported:
1. **Path A — Native Windows Development Setup** (`.venv` Python 3.11.9 + Docker `evidencedesk-postgres` on `127.0.0.1:5433` + host Ollama on `127.0.0.1:11434`). See `LAPTOP_SETUP.md`.
2. **Path B — Containerized Backend + PostgreSQL + Host Ollama** (`apps/api/Dockerfile`, `compose.deploy.yaml`, `.env.deploy.example`).

---

## 2. Containerized Deployment (Path B)

### 2.1 Host Connectivity & Model Cache
- **Windows / macOS Docker Desktop**: `OLLAMA_BASE_URL=http://host.docker.internal:11434` reaches the host Ollama daemon without exposing Ollama to `0.0.0.0` public interfaces.
- **Linux**: `compose.deploy.yaml` includes `extra_hosts: ["host.docker.internal:host-gateway"]`. Ensure host Ollama listens on the Docker bridge gateway or use host networking only if explicitly permitted.
- **Model Cache Mounting**: Set `HF_CACHE_HOST_PATH` in `.env.deploy` to your local HuggingFace cache directory (e.g. `C:\Users\<user>\.cache\huggingface` on Windows or `~/.cache/huggingface` on Linux) so `BAAI/bge-small-en-v1.5` loads offline without image-build downloads.

### 2.2 Migration & Bootstrap Separation
Database maintenance is strictly separated from the API runtime container:
- `migrate` (`--profile ops`) uses `MIGRATION_DATABASE_URL` (`ed_migrator_deploy`).
- `bootstrap` (`--profile ops`) uses migrator/admin credentials and runs `python -m app.auth.bootstrap`.
- `api` receives **only** the restricted `ed_runtime_deploy` `DATABASE_URL` (`NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, `NOINHERIT`, no DDL, no `audit_logs` mutation).

```powershell
# 1. Prepare deployment env (never commit .env.deploy)
Copy-Item .env.deploy.example .env.deploy
# Edit .env.deploy with strong passwords and HF_CACHE_HOST_PATH

# 2. Start isolated PostgreSQL
docker compose -f compose.deploy.yaml --env-file .env.deploy up -d deploy-db

# 3. Run explicit migrations (ed_migrator_deploy)
docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm migrate

# 4. Provision restricted runtime role & initial admin (idempotent)
docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm bootstrap

# 5. Start single-process API
docker compose -f compose.deploy.yaml --env-file .env.deploy up -d api
```

---

## 3. Configuration Profiles & Secrets

All documented variables map directly to `app.core.config.Settings`:
- **Production-like (`APP_ENV=production`)**:
  - `AUTH_MODE=database`, `ALLOW_LEGACY_STATIC_KEYS=false` (mandatory; startup fails if unsafe privileges or legacy static keys are enabled).
  - `EXPECTED_ALEMBIC_REVISION=0011_protect_audit_logs` (readiness `/ready` returns `503` on mismatch).
  - `METRICS_ENDPOINT_ENABLED=false` (or `true` requiring global superuser `metrics:read`).
  - `TRUSTED_PROXY_CIDRS=` (empty unless behind a trusted reverse proxy).
- **Accepted CPU Generation Configuration**:
  - `GENERATION_PROVIDER=ollama`, `GENERATION_MODEL=qwen3:4b-instruct-2507-q4_K_M`
  - `OLLAMA_NUM_CTX=4096`, `OLLAMA_NUM_PREDICT=512`, `OLLAMA_KEEP_ALIVE=5m`
  - `MAX_CONCURRENT_GENERATIONS=1`, `MAX_PENDING_GENERATIONS=4`, `GENERATION_ADMISSION_TIMEOUT_SECONDS=5.0`
  - `QA_OVERALL_TIMEOUT_SECONDS=90.0`, `OLLAMA_TIMEOUT_SECONDS=80.0`, `OLLAMA_CONNECT_TIMEOUT_SECONDS=5.0`
  - `EMBEDDING_BATCH_SIZE=32`, `INGESTION_WORKER_CONCURRENCY=1`

---

## 4. Backup, Restore & Operations Runbook

### 4.1 Database Backup & Disposable Restore Drill
> **Important**: PostgreSQL backups do **not** back up uploaded original files in `DOCUMENT_STORAGE_PATH` (`./data/documents` or `deploy_documents_data`). Back up both PostgreSQL and document storage together to maintain metadata-to-file consistency.

```powershell
# Custom-format binary-safe backup (Windows + Docker)
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
docker exec evidencedesk-postgres pg_dump -Fc -U evidencedesk -d evidencedesk -f "/tmp/evidencedesk_${ts}.dump"
docker cp "evidencedesk-postgres:/tmp/evidencedesk_${ts}.dump" "data/backups/evidencedesk_${ts}.dump"
docker exec evidencedesk-postgres rm "/tmp/evidencedesk_${ts}.dump"

# Validate archive TOC
docker exec -i evidencedesk-postgres pg_restore --list < "data/backups/evidencedesk_${ts}.dump"

# Disposable restore drill (never overwrite evidencedesk)
docker exec evidencedesk-postgres psql -U evidencedesk -d postgres -c "CREATE DATABASE evidencedesk_restore_drill;"
docker cp "data/backups/evidencedesk_${ts}.dump" "evidencedesk-postgres:/tmp/drill.dump"
docker exec evidencedesk-postgres pg_restore -U evidencedesk -d evidencedesk_restore_drill /tmp/drill.dump
# Verify counts, then drop disposable DB:
docker exec evidencedesk-postgres psql -U evidencedesk -d postgres -c "DROP DATABASE evidencedesk_restore_drill;"
docker exec evidencedesk-postgres rm /tmp/drill.dump
```

### 4.2 Startup, Shutdown & Troubleshooting
- **Startup order**: PostgreSQL (`healthy`) -> Ollama (`127.0.0.1:11434`) -> FastAPI (`uvicorn --workers 1`).
- **Shutdown order**: Stop FastAPI (`SIGTERM`, waits up to `INGESTION_SHUTDOWN_GRACE_SECONDS=15.0` for active jobs) -> stop Ollama if desired -> stop PostgreSQL.
- **Health & Readiness**: `GET /health` checks process liveness; `GET /ready` checks DB connectivity, `EXPECTED_ALEMBIC_REVISION`, and worker manager state (`503` if degraded).
- **Ollama Unavailable**: `POST /qa/answer` returns `503` (`generation_connection_error` / `generation_timeout`); verify `ollama ps` and `OLLAMA_BASE_URL`.
- **Ingestion Recovery**: On startup, `IngestionService.recover_stale_jobs()` / durable queue lease reaper resets expired `RUNNING` jobs to `RETRY_WAIT` or `FAILED`.
- **Resource Limits**: `429` indicates rate limiting (`RATE_LIMIT_*`); `413` indicates upload size limit (`MAX_UPLOAD_SIZE_MB=25`); `507` indicates `MIN_FREE_DISK_MB=256` or `ENOSPC`; `503` on QA indicates generation queue saturation (`MAX_CONCURRENT_GENERATIONS=1`, `MAX_PENDING_GENERATIONS=4`).
- **Logs & Metrics**: Structured JSON logs in `production` (`LOG_FORMAT=json`) include `request_id` (`X-Request-ID`), `document_id`, `job_id`, and `attempt_number` without secrets. `GET /metrics` requires global superuser (`system:admin` / `metrics:read`) when enabled.

---

## 5. Containerized Full-Stack Deployment (`compose.deploy.yaml`)

Stage 11B verifies an isolated, containerized full-stack deployment (`evidencedesk-deploy`) using:
- **`deploy-db`**: `pgvector/pgvector:0.8.0-pg16` (`622 MB`, bound to `127.0.0.1:5434`, isolated `deploy_postgres_data` volume).
- **`api`**: `apps/api/Dockerfile` (`python:3.11.9-slim-bookworm` + CPU-only PyTorch, `2.24 GB`, non-root `appuser` `10001`, bound to `127.0.0.1:8001`, read-only BGE cache mount, `host.docker.internal:11434` to host Ollama).
- **`web`**: `apps/web/Dockerfile` (multi-stage `node:22-slim` with `output: "standalone"`, `385 MB`, non-root `nextjs` `10001`, bound to `127.0.0.1:3001`, server-side BFF calling `http://api:8000`).

### 5.1 Provisioning, Migration & Startup
1. Copy `.env.deploy.example` to git-ignored `.env.deploy`, set strong `DEPLOY_POSTGRES_ADMIN_PASSWORD`, and set `HF_CACHE_HOST_PATH` to the local HuggingFace cache containing `BAAI/bge-small-en-v1.5`. Protect `.env.deploy` and `data/deploy_secrets/` with owner-only ACLs.
2. Build images:
   `docker compose -f compose.deploy.yaml --env-file .env.deploy build api web`
3. Start `deploy-db` and enable `pgvector` once as cluster admin (since `ed_migrator_deploy` is intentionally `NOSUPERUSER`):
   `docker compose -f compose.deploy.yaml --env-file .env.deploy up -d deploy-db`
   `docker exec evidencedesk-deploy-deploy-db-1 psql -U postgres -d evidencedesk_deploy -c "CREATE EXTENSION IF NOT EXISTS vector;"`
4. Provision least-privilege roles (`ed_migrator_deploy` and `ed_runtime_deploy`), sync generated role passwords into `.env.deploy`, migrate to `0011_protect_audit_logs`, re-run `provision-roles` to apply table grants, and bootstrap the initial admin key (saved to `data/deploy_secrets/bootstrap-admin.json`):
   `docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm provision-roles`
   `docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm migrate`
   `docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm provision-roles`
   `docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm bootstrap`
5. Start host `ollama serve` (`127.0.0.1:11434`) and bring up the full stack:
   `docker compose -f compose.deploy.yaml --env-file .env.deploy up -d deploy-db api web`

### 5.2 Manual Browser Verification Walkthrough
1. Ensure host Ollama and `compose.deploy.yaml` (`deploy-db`, `api`, `web`) are running and healthy.
2. Retrieve the bootstrap key from `data/deploy_secrets/bootstrap-admin.json` (`api_key` field; do not log or commit).
3. Open `http://127.0.0.1:3001/connect` in your browser, paste the API key, select the workspace, and click **Connect** (verify `Backend Ready` badge).
4. Open `/documents`, upload a `.md` or `.pdf` file, watch `/ingestion` reach `succeeded`/`ready`, then ask grounded and unsupported questions in `/ask` (inspecting `[1]` citations in the Evidence Inspector).
5. Open `/settings` to inspect members, API keys, and audit logs, then click **Disconnect**.
