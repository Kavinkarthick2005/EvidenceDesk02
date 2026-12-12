# EvidenceDesk — Local-First Evidence-Grounded RAG Platform

**EvidenceDesk** is a local-first, multi-tenant document question-answering platform built to produce citation-verified answers, abstain honestly when evidence is insufficient, and enforce strict workspace isolation from the browser session down to PostgreSQL privileges.

> **Deployment Scope:** EvidenceDesk is designed for local or controlled single-host deployment (`uvicorn --workers 1`, host-bound Ollama, single-process Next.js BFF). A fresh machine requires downloading Python/Node dependencies and local model weights (`BAAI/bge-small-en-v1.5` and `qwen3:4b-instruct-2507-q4_K_M`) before running in offline mode.

---

## 1. Problem Statement

Standard RAG demos often hallucinate unsupported claims, leak secrets into frontend bundles, or lack durable ingestion and tenant boundaries. EvidenceDesk addresses this by separating retrieval, generation, citation validation, and authorization into a single auditable modular monolith where every substantive claim is checked against retrieved passages and every workspace resource fails closed.

---

## 2. Core Capabilities

- **Document Ingestion & Durable Queue:** Upload PDF, Markdown, and plain-text files (`<= 25 MB`) with streaming ASGI size enforcement, single-transaction metadata + `ingestion_jobs` persistence, `SELECT FOR UPDATE SKIP LOCKED` claiming, `attempt_token` lease fencing, bounded retries, and startup stale-lease recovery.
- **Hybrid Retrieval + RRF:** Combines `pgvector` (`0.8.0`) 384-dimensional cosine similarity (`BAAI/bge-small-en-v1.5`) with PostgreSQL `tsvector` GIN full-text search via Reciprocal Rank Fusion (`hybrid_rrf`).
- **Grounded QA & 3-Tier Abstention:** Synchronous generation via host Ollama (`qwen3:4b-instruct-2507-q4_K_M`) with `[n]` citation marker validation, interactive Evidence Inspector, and explicit abstention when evidence is missing or ungrounded.
- **Multi-Tenant Security & Auditability:** Workspace-bound scoped API keys (`Role Ceiling ∩ Key Scopes`), Next.js Server-Side BFF with `HttpOnly` `ed_session` cookies and CSRF `Origin` checks, least-privilege PostgreSQL roles (`ed_migrator_deploy` vs. `ed_runtime_deploy`), and SQL triggers enforcing append-only `audit_logs`.

---

## 3. Application Screenshots & Browser Acceptance

> **Manual Authenticated Browser Acceptance (`http://127.0.0.1:3001`):** Verified on `EvidenceDesk Demo` across desktop dark mode and responsive mobile QA rendering:
> - Grounded factual answering: `12.58s`
> - Multi-document synthesis: `13.75s` (two grounded source citations)
> - Unsupported-question abstention: `16.22s` (`tier_2_generator_gate`)
> - Missing-citation rejection: `6.71s` (`tier_3_grounding_gate`)
>
> *Note: These timings are observed manual browser interactions, not controlled performance benchmarks. Sanitized screenshots and minor UI polish / remaining manual interactions remain pending follow-up.*

---

## 4. Architecture & RAG Pipeline

```mermaid
flowchart TD
    Browser["Browser (127.0.0.1:3001)"] -->|HttpOnly ed_session| Web["Next.js 15 BFF (UID 10001)"]
    Web -->|Bearer API Key| API["FastAPI Monolith (UID 10001)"]
    API --> Worker["Durable Ingestion Worker"]
    API --> QA["QA & Citation Validator"]
    Worker --> BGE["Offline BGE Embedder (384-d CPU)"]
    QA --> BGE
    QA -->|host.docker.internal:11434| Ollama["Host Ollama (qwen3:4b-instruct-2507-q4_K_M)"]
    API --> DB[("PostgreSQL 16 + pgvector 0.8.0")]
    Worker --> DB
    QA --> DB
```

```mermaid
flowchart LR
    Q["Query"] --> Dense["pgvector Cosine Search"]
    Q --> Lex["PostgreSQL tsvector GIN"]
    Dense --> RRF["Reciprocal Rank Fusion (K=60)"]
    Lex --> RRF
    RRF --> Ctx["Context Builder ([1]..[K])"]
    Ctx --> LLM["Host Ollama Generation"]
    LLM --> Gate{"Answerability & [n] Citation Check"}
    Gate -->|Valid| Ans["Grounded Answer + Citations"]
    Gate -->|Missing/Invalid| Abstain["Explicit Abstention"]
```

Detailed diagrams for ingestion, lease recovery, RBAC, key lifecycle, and Docker deployment are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 5. Technology Stack

| Layer | Technology |
|---|---|
| **Frontend** | Next.js 15.5.29 (App Router, `standalone`), React 19, TypeScript (strict), Tailwind CSS v4, TanStack Query, Lucide |
| **Backend** | Python 3.11.9, FastAPI, Pydantic v2, SQLAlchemy 2, Alembic (`0011_protect_audit_logs`), Uvicorn |
| **Database** | PostgreSQL 16 with `pgvector` 0.8.0 |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (384-d, CPU-only PyTorch via `sentence-transformers`) |
| **Generation** | Host Ollama (`qwen3:4b-instruct-2507-q4_K_M`) |
| **Containers & Testing** | Docker Compose, `pytest`, `ruff`, `vitest` 5.1.2, ESLint |

---

## 6. Repository Structure

```text
EvidenceDesk02/
├── apps/
│   ├── api/                 # FastAPI backend, Alembic migrations, services, pytest suite
│   │   ├── alembic/         # Revisions 0001 through 0011_protect_audit_logs
│   │   ├── app/             # Auth, DB, embeddings, ingestion, retrieval, QA, routes
│   │   ├── tests/           # Unit, integration, security, and frozen eval fixtures
│   │   └── Dockerfile       # python:3.11.9-slim-bookworm + CPU-only PyTorch (UID 10001)
│   └── web/                 # Next.js 15 App Router UI + server-side BFF + Vitest suite
│       ├── src/             # Pages (/connect, /, /documents, /ingestion, /ask, /settings)
│       └── Dockerfile       # Multi-stage node:22-slim standalone build (UID 10001)
├── docs/                    # ARCHITECTURE.md, BENCHMARKS.md, DEMO_GUIDE.md, DEPLOYMENT.md, etc.
├── compose.yaml             # Local dev PostgreSQL + pgvector (127.0.0.1:5433)
├── compose.deploy.yaml      # Isolated full-stack deployment (db, api, web, ops profiles)
├── .env.example             # Native development template
└── .env.deploy.example      # Containerized deployment template
```

---

## 7. Installation & Deployment

### Native Development Setup
1. Copy `.env.example` to `.env` and configure local PostgreSQL and Ollama settings.
2. Start PostgreSQL (`docker compose up -d db`), create `.venv` (`python -m venv .venv`), and install backend dependencies (`pip install -e "apps/api[test]"`).
3. Run migrations (`alembic upgrade head`), start host `ollama serve`, and start FastAPI (`uvicorn app.main:app --app-dir apps/api --host 127.0.0.1 --port 8000`).
4. In `apps/web`, run `npm ci && npm run dev` (or `npm run build && npm run start`). See [LAPTOP_SETUP.md](LAPTOP_SETUP.md) and [docs/FRONTEND_SETUP.md](docs/FRONTEND_SETUP.md).

### Isolated Docker Deployment (`compose.deploy.yaml`)
1. Copy `.env.deploy.example` to `.env.deploy`, set `DEPLOY_POSTGRES_ADMIN_PASSWORD`, and point `HF_CACHE_HOST_PATH` to your local HuggingFace cache containing `BAAI/bge-small-en-v1.5`.
2. Build images: `docker compose -f compose.deploy.yaml --env-file .env.deploy build api web`
3. Start `deploy-db` and initialize `pgvector` once as cluster admin (`ed_migrator_deploy` is `NOSUPERUSER`):
   ```powershell
   docker compose -f compose.deploy.yaml --env-file .env.deploy up -d deploy-db
   docker exec evidencedesk-deploy-deploy-db-1 psql -U postgres -d evidencedesk_deploy -c "CREATE EXTENSION IF NOT EXISTS vector;"
   ```
4. Provision least-privilege roles (`ed_migrator_deploy`, `ed_runtime_deploy`), sync generated passwords into `.env.deploy`, run Alembic migrations, re-apply table grants, and bootstrap the initial admin key (written to `data/deploy_secrets/bootstrap-admin.json`):
   ```powershell
   docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm provision-roles
   docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm migrate
   docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm provision-roles
   docker compose -f compose.deploy.yaml --env-file .env.deploy --profile ops run --rm bootstrap
   ```
5. Start host `ollama serve` (`127.0.0.1:11434`), then launch the stack (`http://127.0.0.1:3001`):
   ```powershell
   docker compose -f compose.deploy.yaml --env-file .env.deploy up -d deploy-db api web
   ```

---

## 8. Authentication & Core Workflows

- **Workspace-Scoped Authentication:** Connect at `/connect` using a workspace-bound API key (`ed_<env>_<prefix>_<secret>`). The Next.js BFF validates the key and stores it only in server-side memory behind an `HttpOnly` `ed_session` cookie.
- **Document & Ingestion Workflow:** Upload `.pdf`, `.md`, or `.txt` files on `/documents`; monitor durable `queued -> running -> succeeded` transitions on `/ingestion`.
- **Grounded QA, Citations & Abstention:** Ask questions on `/ask` using `hybrid_rrf`. Click `[1]`/`[2]` citation markers to inspect exact source chunks in the Evidence Inspector. Unsupported queries return explicit abstention (`no_evidence_found` / `insufficient_evidence`).

---

## 9. Evaluation Methodology & Verified Benchmarks

- **Comparative Model Selection (Stage 9.3D.3, Ryzen 7 5800H CPU, 15.4 GB RAM):** Switching from `qwen3:4b` (thinking) to `qwen3:4b-instruct-2507-q4_K_M` reduced 4-case matched median latency from `56.569s` to `10.2165s` (`-81.9%`, `~5.54x` speedup) and achieved `16/16` on bounded synthetic acceptance (`0` timeouts; warm BGE query embedding `13.4–15.5 ms`).
- **Containerized Smoke (Stage 11B):** 3 real QA requests via `http://127.0.0.1:3001` completed in `4.77s`, `4.57s`, and `4.29s` (median `4.57s`), with 2 grounded cited answers and 1 abstention.
- See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for hardware details, caveats, and historical evaluation status.

---

## 10. Security, Backup & Testing

- **Security Architecture:** Legacy static keys disabled in production (`ALLOW_LEGACY_STATIC_KEYS=false`); non-root containers (`UID 10001`); loopback-only ports (`127.0.0.1`); SQL-enforced append-only `audit_logs`; process-local rate limits and upload size guards (`25 MB`). See [SECURITY.md](SECURITY.md) and [docs/security/THREAT_MODEL.md](docs/security/THREAT_MODEL.md).
- **Backup & Restore:** Back up PostgreSQL (`pg_dump -Fc`) and `deploy_documents_data` together to keep metadata and file storage consistent; verify with disposable `pg_restore` drills (see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)).
- **Testing Commands:**
  - Frontend (`apps/web`): `npm ci`, `npm run typecheck`, `npm run lint`, `npm test`, `npm run build`, `npm audit`, `npm audit --omit=dev`
  - Backend: `.\.venv\Scripts\ruff.exe check apps/api` and `.\.venv\Scripts\pytest.exe apps/api/tests --ignore=apps/api/tests/test_ollama_acceptance.py --ignore=apps/api/tests/test_qwen_quality_evaluation.py`

---

## 11. Known Limitations & Troubleshooting

- **Single-Host Scope:** Rate limits, generation slots (`MAX_CONCURRENT_GENERATIONS=1`), and BFF `ed_session` storage are process-local (`web` restarts clear active browser sessions).
- **Synchronous QA:** `POST /qa/answer` is synchronous (`90s` deadline); token streaming is not implemented.
- **Host Ollama:** Ollama runs on the host (`127.0.0.1:11434`), reached by containers via `host.docker.internal:11434`. If QA returns `503`, verify `ollama serve` is running.
- **Historical Evaluation Artifacts:** The prior-machine `evidencedesk_eval` database and Stage 7/8 JSON reports are absent locally; `test_stage8_evaluation_report_exists` (or equivalent artifact check) remains an expected failure in the offline suite.
