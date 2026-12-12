# EvidenceDesk Frontend Setup & Architecture (Stage 10A)

## 1. Prerequisites
- **Node.js**: `v22.19.0` (Node 20+ / 22 LTS supported by Next.js 15.5)
- **npm**: `10.9.3`
- **Backend**: EvidenceDesk FastAPI running locally (default `http://127.0.0.1:8000`)

## 2. Installation & Configuration
```powershell
cd apps/web
npm install
Copy-Item .env.local.example .env.local
```

Server-side environment variables (`apps/web/.env.local`):
- `EVIDENCEDESK_API_BASE_URL=http://127.0.0.1:8000`
- `EVIDENCEDESK_SESSION_TTL_SECONDS=3600`
- `EVIDENCEDESK_WEB_ORIGIN=` (optional explicit origin if behind a reverse proxy)
- `EVIDENCEDESK_COOKIE_SECURE=false` (auto-enabled on HTTPS)

> Never store backend API keys in `NEXT_PUBLIC_*` environment variables, `localStorage`, or `sessionStorage`.

## 3. Startup Order
1. Start PostgreSQL (`docker compose up -d db`).
2. Start host Ollama (`127.0.0.1:11434`) for real-model QA.
3. Start FastAPI backend (`.\.venv\Scripts\uvicorn.exe app.main:app --app-dir apps/api --host 127.0.0.1 --port 8000`).
4. Start Next.js frontend:
   - Development: `cd apps/web && npm run dev` (`http://127.0.0.1:3000`)
   - Production: `cd apps/web && npm run build && npm run start`

## 4. Security & BFF Session Architecture
- **Server-Side Session Store** (`apps/web/src/lib/auth/session.ts`): Stores `{ apiKey, workspaceId, workspace, expiresAt }` in a bounded in-memory `Map` (max `1000` sessions, TTL enforced).
- **Cookie Contract**: Sets an opaque random `ed_session` ID in an `HttpOnly`, `SameSite=Lax`, `Path=/` cookie.
- **Allowlisted BFF Routes** (no unrestricted catch-all proxy):
  - `GET|POST|DELETE /api/auth/session`
  - `GET /api/backend/health`
  - `GET|POST /api/backend/documents` (`POST` uses bounded streaming `TransformStream` forwarding up to `25 MB + 1 MB` multipart framing and max `4` concurrent BFF uploads, propagating cancellation without `request.formData()` buffering)
  - `GET|DELETE /api/backend/documents/[documentId]`
  - `POST /api/backend/documents/[documentId]/ingest`
  - `GET /api/backend/documents/[documentId]/ingestion`
  - `POST /api/backend/qa/answer` (bounded `32 KB` JSON body, `qa:answer` scope via backend, `95s` deadline, no automatic retries, `AbortSignal` cancellation propagation; remote Ollama inference may continue briefly after browser cancel)
  - `GET /api/backend/workspaces`
  - `GET|PATCH /api/backend/workspaces/[workspaceId]`
  - `GET|POST /api/backend/workspaces/[workspaceId]/members`
  - `PATCH|DELETE /api/backend/workspaces/[workspaceId]/members/[userId]`
  - `GET|POST /api/backend/workspaces/[workspaceId]/api-keys` (`Cache-Control: no-store`, bounded `16 KB` body, never logs secrets)
  - `DELETE /api/backend/workspaces/[workspaceId]/api-keys/[keyId]` (invalidates current BFF session if `key_prefix` matches)
  - `POST /api/backend/workspaces/[workspaceId]/api-keys/[keyId]/rotate` (`Cache-Control: no-store`, never silently replaces session credential)
  - `GET /api/backend/workspaces/[workspaceId]/audit-logs` (read-only paginated audit trail)
- **One-Time Secret Handling**: Newly issued or rotated API-key secrets are held only in ephemeral component state inside `OneTimeSecretDialog`, never stored in `localStorage`, `sessionStorage`, TanStack Query caches, URLs, logs, or toasts, and cleared on close, unmount, logout, or workspace switch.
- **Unsupported Administration Operations**: Global user provisioning (`POST /admin/users`), global workspace creation (`POST /workspaces`), email invitations, password/SSO auth, and permanent workspace deletion are intentionally not exposed in `/settings`.
- **QA Workspace & XSS Protections**: `/ask` uses `hybrid_rrf` by default, keeps at most `20` independent Q&A entries in memory (never in `localStorage`/`sessionStorage`), clears state on logout/workspace switch, ignores stale in-flight responses, and renders answers via `SafeAnswerText` without `dangerouslySetInnerHTML`, raw HTML, or external images.
- **Compiler-Enforced Server-Only Boundaries**: `server-only@0.0.1` is imported in `session.ts`, `backend-client.ts`, `admin-bff.ts`, and `lib/config/env.ts` (enforced by Next.js `next build` and ESLint `no-restricted-imports`).
- **Dependency Security Status**: Production `npm audit --omit=dev` reports **0 vulnerabilities** (`postcss@8.5.35` override applied across `next@15.5.29` and `@tailwindcss/postcss@4.3.5`). Full `npm audit` retains `tinypool`/`@vitest/mocker` dev-only advisories under `vitest@3.2.7`.
- **Ingestion Polling Policy**: `/ingestion` polls only active jobs (`queued`, `running`, `retry_wait`) every `1.5s` via TanStack Query, pauses when the page is hidden (`refetchIntervalInBackground: false`), respects `Retry-After` / exponential backoff, and stops on terminal states or logout.
- **CSRF Protection**: State-changing BFF routes (`POST`, `DELETE`) validate `Origin`/`Referer` and `Sec-Fetch-Site` via `validateSameOrigin`.
- **Single-Process Limitation**: In-memory session storage and the BFF concurrent-upload counter require a single Next.js server process; restarting the frontend clears active sessions.

## 5. Verification Commands
```powershell
cd apps/web
npm run typecheck
npm run lint
npm test
npm run build
```

## 6. Demonstration Workflow
1. Start PostgreSQL (`docker compose up -d db`), Ollama (`127.0.0.1:11434`), FastAPI (`uvicorn --workers 1`), and `apps/web` (`npm run dev` or `npm run start`).
2. Open `/connect`, enter a scoped workspace API key, and verify `Backend Ready` in the header.
3. Open `/documents`, upload a synthetic `.md` or `.pdf` file, and observe `/ingestion` transitioning from `queued`/`running` to `ready`/`succeeded`.
4. Open `/ask`, submit a grounded question with `hybrid_rrf`, click `[1]` to inspect the source excerpt in the right-hand Evidence Inspector, and test an unsupported question to demonstrate abstention.
5. Open `/settings` to inspect workspace metadata, members, API keys (one-time secret modal), and read-only audit logs, then click **Disconnect** to clear the server session.

## 7. Stage 11 Deployment & Dependency Remediation Status
- **Containerized Frontend (`apps/web/Dockerfile`)**: Multi-stage `node:22-slim` build using `output: "standalone"` (`385 MB` final image, non-root `nextjs` user `10001`). Because `package-lock.json` was generated on Windows, `apps/web/Dockerfile` installs pinned Linux native binaries (`lightningcss-linux-x64-gnu@1.33.0`, `@tailwindcss/oxide-linux-x64-gnu@4.3.5`) with `--no-save` during build.
- **Containerized Browser Walkthrough**: Start `compose.deploy.yaml` (`deploy-db`, `api`, `web`) and host Ollama, read the bootstrap key from `data/deploy_secrets/bootstrap-admin.json`, and open `http://127.0.0.1:3001/connect` to complete authenticated visual verification across `/documents`, `/ingestion`, `/ask`, and `/settings`.
- **Production Dependencies**: `npm audit --omit=dev` reports `0` vulnerabilities (`postcss@8.5.35` override verified).
- **Development Dependency Remediation Proposal**: Remaining `npm audit` findings (`2` critical, `1` moderate) reside exclusively in dev-only test tooling (`vitest` -> `vite` / `esbuild` transitive chain, never shipped in the standalone runtime container). Remediate in a dedicated maintenance window by upgrading `vitest` and `@vitejs/plugin-react` to current major releases, regenerating `apps/web/package-lock.json`, and re-running `npm test`, `npm run typecheck`, `npm run lint`, and `npm run build` (never use `npm audit fix --force`).
