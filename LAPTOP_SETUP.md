# EvidenceDesk — Laptop Bootstrap & AI IDE Context Guide

This document instructs both you and any AI coding assistant / IDE on a new machine after cloning this repository. It explains what is intentionally excluded from Git (`.venv/`, `.env`, `data/`, and Docker volume state) and how to recreate the complete runtime environment, dependencies, and container infrastructure locally.

---

## 1. Repository & Rules Orientation (For the AI IDE)

Before making changes on the new laptop, read:
- `AGENTS.md` — mandatory engineering, security, testing, and git rules.
- `README.md` — project overview and baseline workflow.
- `docs/PRD.md` & `docs/ARCHITECTURE.md` — product requirements and modular monolith boundaries.
- `docs/security/THREAT_MODEL.md` & `SECURITY.md` — security assumptions and mitigations.
- `.github/workflows/ci.yml` — authoritative lint, migration, and offline test commands.

Application layout:
- `apps/api/` — Python FastAPI modular monolith (`app/main.py` -> `create_app()`), SQLAlchemy models (`app/models/`), Alembic migrations (`apps/api/alembic/versions/0001_*.py` through `0008_*.py`), retrieval/reranking/generation/evaluation/auth services, and `tests/`.
- `compose.yaml` — local PostgreSQL + `pgvector` container (`pgvector/pgvector:0.8.0-pg16`).
- `alembic.ini` — root Alembic configuration pointing to `apps/api/alembic` with `prepend_sys_path = %(here)s/apps/api`.

---

## 2. What Is Excluded by `.gitignore` (And Why)

Even when this repository is private on GitHub, `.gitignore` intentionally excludes local environment and runtime directories:

| Path | Excluded? | Why it is not in Git | How it is recreated on the laptop |
|---|---|---|---|
| `.venv/` | Yes | OS/path-specific Python environment (~1.13 GB; contains `torch_cpu.dll` at ~292 MB, which exceeds GitHub's 100 MB file limit). | Recreated from `apps/api/pyproject.toml` (`pip install -e "apps/api[test]"`). |
| `.env` | Yes | Local machine configuration and credentials (`AGENTS.md` forbids committing `.env` or real secrets). | Copied from `.env.example` and customized locally. |
| `data/` | Yes | Local uploaded documents (`data/documents/`), DB dumps (`data/backups/`), and JSON eval outputs (`data/evaluation_reports/`). | Created automatically at runtime; evaluation fixtures live in `apps/api/tests/evaluation/fixtures/`. |
| Docker volume `evidencedesk_postgres_data` | Outside repo | Managed by Docker Engine for PostgreSQL storage. | Created by `docker compose up -d db` and initialized via `alembic upgrade head`. |
| `__pycache__/`, `.pytest_cache/`, `.ruff_cache/` | Yes | Ephemeral build/test caches. | Regenerated automatically by Python, pytest, and ruff. |

*(Note: If a `scratch/` directory exists in the repo, it contains ad-hoc local diagnostic scripts and run JSON snapshots, not application runtime code.)*

---

## 3. Exact Environment Breakdown

### A. Python Dependencies & Libraries (`.venv/`)
All backend runtime and test dependencies are declared in `apps/api/pyproject.toml` (Python `>=3.11`; CI targets `3.11`):
- Web & settings: `fastapi`, `starlette`, `pydantic`, `pydantic-settings`, `uvicorn[standard]`, `httpx`
- Database & migrations: `sqlalchemy`, `alembic`, `psycopg[binary]`, `pgvector`
- Extraction, chunking & embeddings: `pypdf`, `markdown-it-py`, `tiktoken`, `sentence-transformers` (installs `torch` and `numpy`)
- Dev & testing (`[test]` extra): `pytest`, `ruff`

Also keep in mind:
- `apps/api/requirements.txt` lists core runtime packages plus `pytest`, while `apps/api/pyproject.toml` is the canonical manifest used by CI (`pip install -e "apps/api[test]"`).

### B. Configuration (`.env`)
Copy `.env.example` to `.env` at the repository root. Settings are loaded via `apps/api/app/core/config.py` (`get_default_env_file()` checks `ENV_FILE`, then repo root `.env`, then `apps/api/.env`):
- **PostgreSQL:** `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST`, `POSTGRES_PORT`, `DATABASE_URL`
- **Storage:** `DOCUMENT_STORAGE_PATH=./data/documents`, `MAX_UPLOAD_SIZE_MB=25`
- **Embeddings:** `EMBEDDING_PROVIDER=sentence_transformers`, `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `EMBEDDING_DIMENSION=384`, `EMBEDDING_BATCH_SIZE=32`, `EMBEDDING_DEVICE=cpu`
- **Retrieval & Reranking:** `RETRIEVAL_STRATEGY=dense_only`, `RETRIEVAL_TOP_K=5`, `RRF_K=60`, `RRF_DENSE_WEIGHT=1.0`, `RRF_LEXICAL_WEIGHT=1.0`, `RERANKER_ENABLED=false`, `RERANKER_PROVIDER=none`, `RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Generation:** `GENERATION_PROVIDER=mock` (or `ollama` with `OLLAMA_BASE_URL=http://localhost:11434` and a local Ollama model)
- **API Security (`apps/api/app/core/config.py`):**
  - `AUTH_ENABLED` defaults to `False` in `development`/`test` (unless `API_KEY` or `ADMIN_API_KEY` is set) and `True` in `production`.
  - When `APP_ENV=production` or `AUTH_ENABLED=true`, both `API_KEY` and `ADMIN_API_KEY` must be non-empty and distinct or startup fails closed.

### C. Containers (`compose.yaml`)
- `compose.yaml` currently defines **only** the `db` service:
  - Image: `pgvector/pgvector:0.8.0-pg16`
  - Container name: `evidencedesk-postgres`
  - Port binding: `127.0.0.1:5432:5432`
  - Volume: `postgres_data` (`evidencedesk_postgres_data`)
- There is **no `Dockerfile` or `api` service** in `compose.yaml`; the FastAPI app runs directly from `.venv`.
- Do **not** run `docker compose down -v` unless you intend to delete the persistent PostgreSQL volume. Use `docker compose stop db` to stop safely.

### D. Local Model Weights & Evaluation Data (`data/`)
- **Embedding / reranker models:** On first non-mock embedding or reranking run (when `TRANSFORMERS_OFFLINE` and `HF_HUB_OFFLINE` are not set to `1`), `sentence-transformers` downloads `BAAI/bge-small-en-v1.5` (and `cross-encoder/ms-marco-MiniLM-L-6-v2` if reranking is enabled) into your local HuggingFace cache (`~/.cache/huggingface`).
- **Evaluation fixtures:** Committed in `apps/api/tests/evaluation/fixtures/` (`architecture_survey.md`, `operations_runbook.md`, `platform_reference_manual.md`, `user_guide.md`). `apps/api/app/evaluation/seeder.py` can ingest these into an evaluation database.
- **`data/documents/`:** Created automatically on document ingestion/upload.

---

## 4. Full Setup Checklist on Your Laptop

### Windows (PowerShell)
```powershell
# 1. Clone and enter the repository
git clone https://github.com/Kavinkarthick2005/EvidenceDesk02.git
cd EvidenceDesk02

# 2. Create local environment file
copy .env.example .env

# 3. Start PostgreSQL + pgvector container
docker compose up -d db

# 4. Create Python virtual environment and install all packages + test tools
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -e "apps/api[test]"

# 5. Apply all Alembic database migrations (0001 through 0008)
.\.venv\Scripts\alembic.exe upgrade head

# 6. Verify lint and offline test suite (matches .github/workflows/ci.yml)
.\.venv\Scripts\ruff.exe check apps/api
.\.venv\Scripts\pytest.exe apps/api/tests -v `
  --ignore=apps/api/tests/test_ollama_acceptance.py `
  --ignore=apps/api/tests/test_qwen_quality_evaluation.py

# 7. Run the FastAPI server locally
.\.venv\Scripts\uvicorn.exe app.main:app --app-dir apps/api --host 127.0.0.1 --port 8000 --reload
```

### macOS / Linux (bash/zsh)
```bash
git clone https://github.com/Kavinkarthick2005/EvidenceDesk02.git
cd EvidenceDesk02
cp .env.example .env
docker compose up -d db

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e "apps/api[test]"

alembic upgrade head
ruff check apps/api
pytest apps/api/tests -v \
  --ignore=apps/api/tests/test_ollama_acceptance.py \
  --ignore=apps/api/tests/test_qwen_quality_evaluation.py

uvicorn app.main:app --app-dir apps/api --host 127.0.0.1 --port 8000 --reload
```

---

## 5. Notes for the AI IDE on the Laptop
1. Verify `docker compose ps` shows `evidencedesk-postgres` healthy before running DB-backed tests or `alembic` commands.
2. Always run `alembic` from the repository root (`d:\EvidenceTask` / `EvidenceDesk02`) so `alembic.ini` resolves `apps/api/alembic` and `prepend_sys_path` cleanly.
3. For offline test runs without downloading HuggingFace weights, set `TRANSFORMERS_OFFLINE=1` and `HF_HUB_OFFLINE=1` (as in `.github/workflows/ci.yml`).
4. To enable real local LLM answers via Ollama, install Ollama on the laptop, pull your model, and set `GENERATION_PROVIDER=ollama` and `GENERATION_MODEL=<model>` in `.env`.

