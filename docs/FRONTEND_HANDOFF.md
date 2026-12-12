# EvidenceDesk Frontend Integration Handoff (Stage 9.4)

This document captures the frozen Stage 9.3E / 9.4 backend API contract derived from the live FastAPI OpenAPI schema.

## 1. Base URL, Auth & Correlation
- **Local Native Base URL**: `http://127.0.0.1:8000` (Containerized: `http://127.0.0.1:8001`).
- **CORS**: Configured via `CORS_ALLOWED_ORIGINS` (default `["http://localhost:3000", "http://127.0.0.1:3000"]`), `allow_credentials=true`, `expose_headers=["X-Request-ID"]`.
- **Authentication Headers**:
  - `Authorization: Bearer <api_key>`
  - Optional `X-Workspace-Id: <workspace_uuid>` (must match the API key's bound workspace; cross-workspace mismatches fail closed with `403`).
- **Correlation Header**: Send or read `X-Request-ID` on every request/response for support tracing.
- **Streaming**: **Not supported.** `POST /qa/answer` is synchronous request/response (`QA_OVERALL_TIMEOUT_SECONDS=90.0`). Do not expect SSE or WebSocket token streaming.

> **Security Requirement for Browser Frontends**: Never embed global superuser or workspace owner/admin API keys in client-side browser bundles. Use either a Next.js Server-Side BFF (Backend-for-Frontend) holding workspace-scoped keys server-side, or prompt the user for a scoped workspace key stored only in memory/session for local single-user demos.

---

## 2. Role Scopes (`app/auth/permissions.py`)
- `viewer`: `documents:read`, `qa:answer`, `evaluation:read`, `workspace:read`
- `member`: `viewer` + `documents:write`, `documents:delete` (owned documents only)
- `admin`: `member` + `documents:delete`, `evaluation:write`, `members:read`, `members:write`, `api_keys:read`, `api_keys:write`, `audit:read`
- `owner`: `admin` + `workspace:admin`
- Global superuser scopes (`workspaces:create`, `system:admin`): never granted by workspace roles.

---

## 3. Core Endpoints & Schemas

### 3.1 Health & Readiness
- `GET /health` -> `200` (`{"status": "ok", ...}`)
- `GET /ready` -> `200` when DB, optional `EXPECTED_ALEMBIC_REVISION`, and worker manager are healthy; `503` when degraded.

### 3.2 Documents & Durable Ingestion
- **Upload**: `POST /documents` (`multipart/form-data`: `file` [PDF, Markdown, plain text; max `25 MB`], query `auto_ingest=true`).
  - Returns `201` `DocumentResponse` (`id`, `original_filename`, `content_type`, `size_bytes`, `sha256`, `status`, `created_at`, `updated_at`, `workspace_id`, `created_by_user_id`).
- **List**: `GET /documents?skip=0&limit=50` -> `200` `DocumentListResponse` (`items`, `total`, `skip`, `limit`).
- **Get Metadata**: `GET /documents/{document_id}` -> `200` `DocumentResponse` (`404` if missing or in another workspace).
- **Trigger / Retry Ingestion**: `POST /documents/{document_id}/ingest` -> enqueues or returns existing active durable job.
- **Poll Ingestion Status**: `GET /documents/{document_id}/ingestion` -> `200` `DocumentIngestionStatusResponse`:
  ```json
  {
    "document_id": "uuid",
    "document_status": "uploaded | processing | ready | failed",
    "job": {
      "id": "uuid",
      "document_id": "uuid",
      "workspace_id": "uuid",
      "status": "queued | running | retry_wait | succeeded | failed | cancelled",
      "attempt_count": 1,
      "max_attempts": 3,
      "error_code": null,
      "next_run_at": "2026-12-12T18:30:00Z",
      "created_at": "2026-12-12T18:30:00Z",
      "started_at": "2026-12-12T18:30:01Z",
      "completed_at": "2026-12-12T18:30:05Z"
    }
  }
  ```
  - Poll every `1–2s` while `document_status` is `uploaded` or `processing` (`job.status` in `queued`, `running`, `retry_wait`). Stop at `ready`/`succeeded` or `failed`/`cancelled`.
- **Delete**: `DELETE /documents/{document_id}` -> `200` `DocumentDeleteResponse` (requires `documents:delete`).

### 3.3 Grounded Question Answering
- **Endpoint**: `POST /qa/answer` (`qa:answer`)
- **Request (`QARequest`)**:
  ```json
  {
    "query": "What is the orbital altitude of Helios-7?",
    "top_k": 5,
    "strategy": "hybrid_rrf",
    "document_ids": null,
    "score_threshold": null,
    "rerank": false
  }
  ```
  - `strategy`: `"dense_only"` (server default), `"lexical_only"`, or `"hybrid_rrf"` (recommended for UI queries).
- **Response (`QAResponse`)**:
  - `answer`: generated text with 1-based citation markers (`[1]`, `[2]`) or safe abstention message.
  - `is_abstained`: `boolean` (`true` when `no_evidence_found`, `insufficient_evidence`, `missing_citations`, or `citation_validation_failed`).
  - `abstention_reason`, `abstention_tier` (`tier_1_retrieval_gate`, `tier_2_generator_gate`, `tier_3_grounding_gate`).
  - `has_citations`, `is_valid_citations`.
  - `citations`: array of `QACitation` (`marker`, `marker_id`, `chunk_id`, `document_id`, `document_filename`, `chunk_index`, `text`, `score`, `page_number`, `page_numbers`, `heading`).

### 3.4 Workspace & Key Management (Admin UI)
- `GET /workspaces`, `POST /workspaces` (`workspaces:create`), `GET /workspaces/{workspace_id}`, `PATCH /workspaces/{workspace_id}`
- `GET|POST /workspaces/{workspace_id}/members`, `PATCH|DELETE /workspaces/{workspace_id}/members/{user_id}`
- `GET|POST /workspaces/{workspace_id}/api-keys`, `DELETE /workspaces/{workspace_id}/api-keys/{key_id}`, `POST /workspaces/{workspace_id}/api-keys/{key_id}/rotate` (plaintext key returned **once** on create/rotate with `Cache-Control: no-store`)
- `GET /workspaces/{workspace_id}/audit-logs`

---

## 4. Error Handling Matrix
| Status | Meaning | Frontend Action |
|---|---|---|
| `401` | Missing, invalid, expired, or revoked API key | Prompt re-authentication |
| `403` | Insufficient scope or workspace mismatch | Show permission error |
| `404` | Resource missing or cross-workspace isolated | Show not-found state |
| `413` | Upload exceeds `MAX_UPLOAD_SIZE_MB` (`25 MB`) | Show file-size error before/after upload |
| `422` | Pydantic validation error (`detail` list) | Highlight invalid form field |
| `429` | Process-local rate limit exceeded | Respect `Retry-After` / backoff |
| `503` | Generation slot saturation, Ollama unavailable, or readiness degraded | Show retryable busy/unavailable state |
| `504` | QA deadline (`90s`) or Ollama timeout (`80s`) exceeded | Offer retry |
| `507` | Insufficient disk headroom (`MIN_FREE_DISK_MB`) / `ENOSPC` | Alert operator |

---

## 5. Stage 10 Frontend Proposal (Design Only)
- **Recommended Stack**: **Next.js (App Router) + React + TypeScript + Tailwind CSS**, using a thin Next.js Server-Side BFF route layer (`/api/ed/*`) so API keys never leak to client JS.
- **Core Views**:
  1. Workspace & Key Session Gate (status check via `/ready`, workspace selector).
  2. Document Library & Upload Panel (drag-and-drop upload, `1.5s` durable ingestion status polling, retry/delete actions).
  3. Grounded Q&A Workspace (query bar, `hybrid_rrf` strategy selector, answer card with clickable `[1]` citation badges, expandable source chunk/page drawer, explicit abstention banner, and `X-Request-ID` display).
  4. Admin Panel (gated by scope: members, API-key lifecycle with one-time copy modal, read-only audit log viewer).
