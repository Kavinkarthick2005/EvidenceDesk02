# EvidenceDesk — System Architecture

**Status:** Implemented modular monolith (Stage 11C Release Candidate baseline)
**Version:** 0.1.0 (`v1.0.0-rc.1` candidate)
**Architecture style:** Local-first modular monolith (single-process FastAPI + Next.js BFF + PostgreSQL 16/pgvector + host Ollama)

---

## 1. Architectural Goals

- Keep the system understandable and deployable as a single cohesive modular monolith without microservices or external message brokers.
- Separate HTTP routes, Next.js server-side BFF session handling, domain services, and infrastructure adapters.
- Enforce workspace tenant isolation, scoped API-key authorization, and least-privilege PostgreSQL runtime roles.
- Ground every substantive answer in retrieved evidence with explicit multi-tier abstention and citation validation.
- Provide durable PostgreSQL-backed ingestion with lease fencing (`attempt_token`), bounded retries, and startup recovery.

---

## 2. Complete System Architecture

```mermaid
flowchart TD
    User["User Browser (127.0.0.1:3001)"] -->|HTTPS/HTTP + HttpOnly ed_session| Web["Next.js 15 App Router + Server BFF (UID 10001)"]
    Web -->|Server-to-Server HTTP + Bearer API Key + X-Request-ID| API["FastAPI Modular Monolith (Uvicorn --workers 1, UID 10001)"]
    API --> Auth["Auth & Tenant Service (Role x Scope Intersection)"]
    API --> IngSvc["Document & Ingestion Queue Service"]
    API --> Worker["In-Process Durable Ingestion Worker (Lease + Heartbeat)"]
    API --> QASvc["QA Orchestration & Citation Validator"]
    IngSvc --> Storage[("Document Storage Volume (/app/data/documents)")]
    Worker --> Storage
    Worker --> BGE["Offline BGE Embedder (BAAI/bge-small-en-v1.5, 384-d CPU)"]
    QASvc --> BGE
    QASvc --> Ollama["Host Ollama Daemon (127.0.0.1:11434 / host.docker.internal:11434, qwen3:4b-instruct-2507-q4_K_M)"]
    Auth --> DB[("PostgreSQL 16 + pgvector 0.8.0 (ed_runtime_deploy)")]
    IngSvc --> DB
    Worker --> DB
    QASvc --> DB
```

*Process-local controls*: rate limiting, in-memory BFF sessions (`MAX_SESSIONS=1000`), and generation admission slots (`MAX_CONCURRENT_GENERATIONS=1`, `MAX_PENDING_GENERATIONS=4`) are process-local to the single-worker deployment.

---

## 3. Document Ingestion Lifecycle

```mermaid
flowchart LR
    Upload["POST /documents (Streaming ASGI Size Guard <= 25 MB)"] --> Save["Validate Type & Write File to Managed Storage"]
    Save --> Tx["Single DB Transaction: Insert Document + IngestionJob (QUEUED)"]
    Tx -->|auto_ingest=false| Uploaded["Document=uploaded (Manual Trigger via POST /documents/{id}/ingest)"]
    Tx -->|auto_ingest=true| Wake["Post-Commit Worker Wakeup + Polling Fallback"]
    Wake --> Claim["Worker Claims Job (SELECT FOR UPDATE SKIP LOCKED + attempt_token)"]
    Claim --> Extract["Extract Text (PDF/MD/TXT) & Token-Aware Chunking"]
    Extract --> Embed["Batch Embed via Cached BGE (384-d CPU)"]
    Embed --> Persist["Transactional Persist Chunks + Embeddings + Verify Lease Token"]
    Persist -->|Success| Ready["Job=SUCCEEDED, Document=ready"]
    Persist -->|Transient Failure| Retry["Job=RETRY_WAIT (Exponential Backoff)"]
    Persist -->|Max Attempts / Fatal| Failed["Job=FAILED, Document=failed"]
```

---

## 4. Hybrid Retrieval & Reciprocal Rank Fusion (RRF)

```mermaid
flowchart TD
    Query["User Query"] --> EmbedQ["Embed Query (Cached BGE, 384-d)"]
    Query --> LexQ["PostgreSQL websearch_to_tsquery"]
    EmbedQ --> Dense["Dense Vector Search (pgvector cosine distance, workspace-scoped)"]
    LexQ --> Lexical["Lexical FTS Search (chunks.tsv GIN index, workspace-scoped)"]
    Dense --> RRF["Reciprocal Rank Fusion: sum(weight / (RRF_K + rank)) (RRF_K=60)"]
    Lexical --> RRF
    RRF --> TopK["Top-K Candidate Chunks (default K=5)"]
    TopK -->|RERANKER_ENABLED=false (production default)| Context["Evidence Context Builder ([1], [2], ...)"]
    TopK -.->|RERANKER_ENABLED=true (optional experimental)| Rerank["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
    Rerank -.-> Context
```

---

## 5. Answerability & Citation Validation

```mermaid
flowchart TD
    Retrieved["Retrieved Top-K Evidence"] --> T1{"Tier 1 Retrieval Gate: Any chunks >= score_threshold?"}
    T1 -->|No| Abstain1["Abstain: no_evidence_found (tier_1_retrieval_gate)"]
    T1 -->|Yes| Gen["Synchronous Ollama Generation (qwen3:4b-instruct-2507-q4_K_M, 80s timeout / 90s QA deadline)"]
    Gen --> T2{"Tier 2 Generator Gate: Model returned explicit abstention?"}
    T2 -->|Yes| Abstain2["Abstain: insufficient_evidence (tier_2_generator_gate)"]
    T2 -->|No| T3{"Tier 3 Grounding Gate: Valid [n] markers & all markers in retrieved set?"}
    T3 -->|Missing Markers| Abstain3a["Abstain: missing_citations (tier_3_grounding_gate)"]
    T3 -->|Invalid / Out-of-Range Markers| Abstain3b["Abstain: citation_validation_failed (tier_3_grounding_gate)"]
    T3 -->|Valid| Answer["Return Grounded Answer + Validated Citations"]
```

---

## 6. Authentication & Authorization (Role x Scope Intersection)

```mermaid
flowchart LR
    Req["Request (Authorization: Bearer ed_<env>_<prefix>_<secret>)"] --> Parse["Parse Prefix & Verify Argon2id/HMAC Secret Hash"]
    Parse --> Active{"Key Active, Unexpired, Workspace Active, Membership Active?"}
    Active -->|No| Deny401["401 Unauthorized (Fail Closed)"]
    Active -->|Yes| WsCheck{"X-Workspace-Id matches Key Workspace?"}
    WsCheck -->|No| Deny403a["403 Forbidden (Cross-Workspace Rejected)"]
    WsCheck -->|Yes| Intersect["Effective Scopes = Role Ceiling(role) INTERSECT Key Scopes (+ Explicit Superuser Scopes if is_superuser)"]
    Intersect --> RouteCheck{"Required Endpoint Scope in Effective Scopes?"}
    RouteCheck -->|No| Deny403b["403 Forbidden + Audit Log (auth.denied)"]
    RouteCheck -->|Yes| Allow["Execute Service with Verified SecurityContext"]
```

---

## 7. API-Key Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Active: POST /workspaces/{id}/api-keys (Plaintext shown once, Cache-Control no-store)
    Active --> GracePeriod: POST .../rotate (grace_period_seconds > 0, sets replaced_by_key_id)
    Active --> Revoked: POST .../rotate (grace_period_seconds = 0)
    Active --> Revoked: DELETE .../api-keys/{key_id}
    Active --> Revoked: Membership Deactivated / Removed
    Active --> Expired: expires_at reached
    GracePeriod --> Revoked: Grace window elapsed
    Revoked --> [*]
    Expired --> [*]
```

---

## 8. Durable Ingestion Retry & Stale-Lease Recovery

```mermaid
flowchart TD
    Start["FastAPI Startup / Periodic Reaper"] --> Scan["Find RUNNING Jobs with lease_expires_at < NOW()"]
    Scan --> CAS["Atomic CAS Transition: RUNNING -> RETRY_WAIT (if attempts < max_attempts) else FAILED"]
    Worker["Active Worker Execution"] --> Heartbeat["Periodic Heartbeat (every 15s, lease=60s) verifying attempt_token"]
    Heartbeat -->|Token Superseded / Expired| Abort["Abort & Rollback Uncommitted Chunks"]
    Heartbeat -->|Valid| Finalize["Terminal DB Update Re-verifies attempt_token & Workspace Active State"]
    Finalize -->|Match| Commit["Commit SUCCEEDED + Document=ready"]
    Finalize -->|Mismatch| Rollback["Rollback Stale Write"]
```

---

## 9. Docker Deployment Architecture (`compose.deploy.yaml`)

```mermaid
flowchart TB
    subgraph Host["Host Machine (Windows / Linux)"]
        OllamaHost["Host Ollama Service (127.0.0.1:11434)"]
        HFCache["Host HuggingFace Cache (BAAI/bge-small-en-v1.5, :ro mount)"]
    end
    subgraph Compose["Docker Compose Network (evidencedesk-deploy)"]
        WebC["web (127.0.0.1:3001->3000, node:22-slim standalone, UID 10001)"]
        ApiC["api (127.0.0.1:8001->8000, python:3.11.9-slim CPU PyTorch, UID 10001)"]
        DbC["deploy-db (127.0.0.1:5434->5432, pgvector/pgvector:0.8.0-pg16)"]
        Ops["ops profile: provision-roles -> migrate -> bootstrap"]
        VolDB[("deploy_postgres_data")]
        VolDocs[("deploy_documents_data")]
    end
    WebC -->|http://api:8000| ApiC
    ApiC -->|ed_runtime_deploy| DbC
    ApiC --> VolDocs
    ApiC -->|ro| HFCache
    ApiC -->|http://host.docker.internal:11434| OllamaHost
    DbC --> VolDB
    Ops -.->|one-shot admin/migrator| DbC
```
