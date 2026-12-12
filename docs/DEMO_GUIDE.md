# EvidenceDesk — Interview & Demonstration Guide

## 1. 30-Second Introduction
> "EvidenceDesk is a local-first, evidence-grounded RAG platform built with FastAPI, PostgreSQL/pgvector, Next.js, and local Ollama models. Unlike generic AI chat wrappers, every substantive claim is validated against retrieved source passages, unsupported questions trigger explicit multi-tier abstention, and all documents, durable ingestion jobs, scoped API keys, and append-only audit logs are strictly isolated per workspace."

---

## 2. Two-Minute Technical Explanation
1. **Modular Monolith Backend (`apps/api`):** FastAPI + SQLAlchemy + Alembic (`0011_protect_audit_logs`) cleanly separates HTTP routes, tenant authorization, durable ingestion, retrieval, generation, and citation validation.
2. **Hybrid Retrieval + Grounding:** Documents are chunked with token awareness and embedded locally using `BAAI/bge-small-en-v1.5` (384-d CPU). Queries combine `pgvector` cosine similarity and PostgreSQL `tsvector` full-text search via Reciprocal Rank Fusion (`hybrid_rrf`). Generation uses `qwen3:4b-instruct-2507-q4_K_M` on host Ollama, followed by three-tier abstention and strict `[n]` citation validation.
3. **Durable PostgreSQL Ingestion Queue:** Uploads persist metadata and an `ingestion_jobs` row in one transaction. An in-process worker claims jobs with `SELECT FOR UPDATE SKIP LOCKED`, maintains a lease (`attempt_token` + heartbeat), retries transient failures, and recovers stale leases on startup.
4. **Security & Frontend BFF (`apps/web`):** Next.js 15 App Router uses a server-side BFF with `HttpOnly` `ed_session` cookies so API keys never enter browser JavaScript. PostgreSQL enforces role separation (`ed_migrator_deploy` vs. restricted `ed_runtime_deploy`) and SQL triggers prevent `UPDATE`/`DELETE`/`TRUNCATE` on `audit_logs`.

---

## 3. Five-Minute Live Demonstration
1. **Start Stack:** Start host `ollama serve`, then `docker compose -f compose.deploy.yaml --env-file .env.deploy up -d deploy-db api web`.
2. **Connect (`http://127.0.0.1:3001/connect`):** Paste the workspace-scoped key from `data/deploy_secrets/demo-workspace-key.json` for `EvidenceDesk Demo` and verify `Backend Ready`.
3. **Documents & Ingestion (`/documents`, `/ingestion`):** Show the two ingested Helios-9 Markdown documents (`ready` / `succeeded`) or upload a new `.md` file and watch durable job progression.
4. **Grounded QA & Citation Inspector (`/ask`):**
   - **Direct Question:** *"What is the orbital altitude and telemetry encryption of Helios-9?"* -> Expected: `540 km` and `AES-256-GCM`, clickable `[1]` citation highlighting `helios_architecture.md`.
   - **Two-Document Synthesis:** *"What are both the primary and failover ground stations for Helios-9, and when does its nightly archive window run?"* -> Expected: `Svalbard` (`helios_architecture.md`) plus `Canberra` and `03:15 UTC` (`helios_operations.md`) with citations to both files.
   - **Unsupported Question:** *"What is the launch budget in euros for Helios-9?"* -> Expected: explicit abstention banner (`insufficient_evidence` / `no_evidence_found`), no fabricated numbers.
5. **Administration (`/settings`):** Inspect workspace metadata, members, scoped API keys (masked prefixes, one-time secret modal on creation/rotation), and append-only audit logs, then click **Disconnect**.

---

## 4. Architecture & Design Rationale Q&A
- **Why local inference?** Keeps sensitive documents on-host with zero external API egress and predictable cost.
- **Why `BAAI/bge-small-en-v1.5`?** Strong 384-dimensional retrieval quality with ~13–15 ms warm query latency on CPU and compact pgvector storage.
- **Why hybrid retrieval + RRF?** Dense embeddings capture semantic paraphrases while PostgreSQL `tsvector` GIN search preserves exact identifiers (e.g., `AES-256-GCM`, `Helios-9`, `03:15 UTC`); RRF (`sum(w / (60 + rank))`) merges both without brittle score-scale tuning.
- **How do answerability & citations work?** Tier 1 checks retrieval scores, Tier 2 honors model-level abstention, and Tier 3 rejects answers missing `[n]` markers or citing out-of-range passages.
- **How does workspace isolation work?** Every key is bound to one workspace (`X-Workspace-Id` mismatch fails closed with `403`), effective permissions equal `Role Ceiling ∩ Key Scopes`, and queries filter by `workspace_id` with composite foreign keys.
- **How does durable ingestion survive restarts?** Jobs live in PostgreSQL (`ingestion_jobs`), not memory; expired leases are fenced via `attempt_token` CAS and re-queued on startup.
- **How was latency optimized?** Switching from thinking-mode `qwen3:4b` (`56.569s` median) to `qwen3:4b-instruct-2507-q4_K_M` (`10.2165s` matched median) yielded an `81.9%` (`~5.54x`) speedup on CPU, alongside caching the BGE provider.
- **Actual limitations & trade-offs:** Single-process worker concurrency (`INGESTION_WORKER_CONCURRENCY=1`), synchronous QA (no token streaming), process-local rate limits and BFF sessions (cleared on `web` restart), and host-bound Ollama rather than containerized GPU inference.

---

## 5. Resume-Ready Project Bullets
- Built **EvidenceDesk**, a local-first, evidence-grounded RAG platform (Python/FastAPI, PostgreSQL/pgvector, Next.js 15/TypeScript, Ollama) with multi-tenant workspace isolation, hybrid dense+lexical RRF retrieval, 3-tier abstention, and strict citation validation.
- Engineered a PostgreSQL-backed durable ingestion queue (`SELECT FOR UPDATE SKIP LOCKED`, `attempt_token` lease fencing, heartbeat, and startup stale-job recovery) and SQL-enforced least-privilege runtime roles with append-only `audit_logs` triggers.
- Reduced CPU-only local LLM QA median latency by **81.9%** (`56.57s` -> `10.22s`, `~5.54x` speedup) by benchmarking and migrating to `qwen3:4b-instruct-2507-q4_K_M` and caching `BAAI/bge-small-en-v1.5` embeddings (`~13–15 ms` warm query).
- Hardened a Next.js Server-Side BFF with `HttpOnly` sessions, CSRF `Origin` validation, `server-only` credential boundaries, and reproducible non-root Docker Compose deployment (`0` production/dev `npm audit` vulnerabilities).
