# EvidenceDesk — Ingestion Integration Design (Stage 9.1A)

## 1. Problem Statement & Operational Context

In the current codebase (Stage 8.6 / 9.0):
- Calling `POST /documents` persists raw file bytes to disk and inserts a database row with status `UPLOADED`.
- `IngestionService.ingest_document(document_id)` coordinates text extraction, structure-aware chunking, vector embedding, and persistence to `chunks` and `chunk_embeddings`.
- However, **`IngestionService` is never invoked by the API routes**. It is only exercised in test suites. As a result, live documents uploaded through the API remain in `UPLOADED` state indefinitely and are never indexed for semantic or lexical retrieval.

This document specifies the minimal, safe integration design to connect upload to ingestion for Stage 9.1B without introducing unbounded CPU starvation in API workers.

---

## 2. Ingestion Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> UPLOADED: POST /documents (file stored, hash verified)
    UPLOADED --> PROCESSING: Ingestion Worker Picked Up
    FAILED --> PROCESSING: POST /documents/{id}/ingest (Retry)
    PROCESSING --> READY: Extraction, Chunking & Embedding Succeeded
    PROCESSING --> FAILED: Extraction, Chunking or Embedding Failed
    READY --> PROCESSING: Re-indexing Triggered
    READY --> [*]: DELETE /documents/{id}
    FAILED --> [*]: DELETE /documents/{id}
```

### State Definitions & Invariants
1. **`UPLOADED`**: Raw file is safely saved in `./data/documents`; database row exists; 0 chunks; 0 embeddings.
2. **`PROCESSING`**: Ingestion has started. Guaranteed that only **one worker** owns this document.
3. **`READY`**: Text extraction, chunking, and dense vector embeddings are transactionally committed; full-text search `tsv` generated column is populated; document is searchable via `RetrievalService`.
4. **`FAILED`**: Ingestion encountered a non-recoverable error (e.g., malformed PDF, encrypted document, token limit error); error details are recorded; 0 chunks/embeddings exist; eligible for retry.

---

## 3. Concurrency Protection & Atomic State Transitions

To prevent duplicate or concurrent ingestion of the same document across multiple threads or workers:

### Atomic Transition Query (`UPLOADED` / `FAILED` -> `PROCESSING`)
```sql
UPDATE documents
SET status = 'processing', updated_at = now()
WHERE id = :document_id
  AND status IN ('uploaded', 'failed')
RETURNING id, original_filename, content_type, storage_key;
```
- If the query returns 1 row: The worker successfully acquired the processing lease.
- If the query returns 0 rows: The document is already `processing` or `ready`. The worker aborts immediately without redundant extraction or model inference.

---

## 4. Workload Isolation: Preventing API Worker CPU Starvation

### The Risk
Generating 384-dimensional dense embeddings via SentenceTransformers (`BAAI/bge-small-en-v1.5`) and PyTorch on CPU is compute-intensive. Running `IngestionService.ingest_document` directly inside the synchronous ASGI request handler would:
1. Block the worker process/thread for several seconds.
2. Cause starvation for incoming HTTP requests (health checks, QA queries).
3. Risk request timeouts on client document uploads.

### Proposed Architecture for Stage 9.1B
```mermaid
flowchart LR
    Client["Client"] -->|POST /documents| API["FastAPI Route"]
    API -->|1. Store Raw File & DB Row| DocSvc["DocumentService"]
    API -->|2. Schedule Task| BG["FastAPI BackgroundTasks"]
    API -->|3. Return 201 Created status=uploaded| Client
    
    subgraph Worker Boundary ["Bounded Worker Pool (Concurrency = 2)"]
        BG -->|4. Acquire Semaphore| Sem["asyncio.Semaphore(2)"]
        Sem -->|5. Threadpool Execution| IngestSvc["IngestionService.ingest_document"]
        IngestSvc --> Extract["ExtractionService"]
        IngestSvc --> Chunk["StructureAwareChunker"]
        IngestSvc --> Embed["EmbeddingService (PyTorch CPU)"]
        IngestSvc -->|6. Commit Chunks & Vectors| DB[(PostgreSQL)]
    end
```

1. **Upload Returns Immediately**: `POST /documents` validates payload size, stores raw file, commits `UPLOADED` record, schedules background execution, and returns `201 Created` with document metadata within < 50ms.
2. **Bounded Concurrency Semaphore**: Background execution is throttled by a server-wide semaphore (`max_concurrent_ingestions = 2`) to ensure CPU inference does not monopolize all host cores.
3. **Decoupled Scaling Path**: For future distributed deployments, replacing `BackgroundTasks` with a message queue (e.g. ARQ or Celery backed by Redis) requires **zero changes** to `IngestionService` logic.

---

## 5. Proposed API Endpoints

### 1. `POST /documents` (Enhanced)
- **Behavior**: Stores file, creates `Document(status='uploaded')`, enqueues background ingestion.
- **Query Parameter**: `auto_ingest: bool = True` (defaults to True; if False, document is uploaded without triggering ingestion).
- **Response**: `201 Created` with `DocumentResponse(id=..., status='uploaded')`.

### 2. `POST /documents/{document_id}/ingest` (New)
- **Behavior**: Manually triggers or retries ingestion for a document in `UPLOADED` or `FAILED` state.
- **Responses**:
  - `202 Accepted`: Ingestion scheduled.
  - `409 Conflict`: Document is already `processing` or `ready`.
  - `404 Not Found`: Document UUID does not exist.

### 3. `GET /documents` (New Document Listing)
- **Behavior**: Paginated listing of documents with optional status filtering.
- **Parameters**: `skip: int = 0`, `limit: int = 50`, `status: DocumentStatus | None = None`.
- **Response**: `DocumentListResponse(items=[...], total=...)`.

### 4. `GET /documents/{document_id}` (Existing)
- **Response**: Returns document status, chunk count, file size, timestamps, and error message if status is `failed`.

---

## 6. Service Call Flow

```
Client                  FastAPI Route              DocumentService       IngestionService         Database
  |                           |                           |                      |                   |
  |--- POST /documents ------>|                           |                      |                   |
  |    (multipart file)       |--- create_document() ---->|                      |                   |
  |                           |                           |--- INSERT Doc ------>|                   |
  |                           |                           |    status='uploaded' |                   |
  |                           |<-- return Document -------|                      |                   |
  |                           |                                                  |                   |
  |<-- 201 Created (uploaded)-|                                                  |                   |
  |                           |--- Enqueue Background Task --------------------->|                   |
  |                           |                                                  |-- UPDATE status ->|
  |                           |                                                  |   ='processing'   |
  |                           |                                                  |                   |
  |                           |                                                  |-- Extract text ---|
  |                           |                                                  |-- Chunk tokens ---|
  |                           |                                                  |-- Generate vectors|
  |                           |                                                  |                   |
  |                           |                                                  |-- INSERT Chunks ->|
  |                           |                                                  |-- INSERT Vectors->|
  |                           |                                                  |-- UPDATE status ->|
  |                           |                                                  |   ='ready'        |
```

---

## 7. Future Workspace Authorization Support

When Stage 9.2 introduces workspaces:
1. `documents` table will include `workspace_id: Mapped[uuid.UUID]`.
2. `create_document` and `ingest_document` will accept an explicit `workspace_id`.
3. Background tasks will propagate the originating `workspace_id`.
4. Ingestion service will verify that the document belongs to the active workspace before mutating chunks or embeddings.

---

## 8. Test Specification (For Stage 9.1B)

1. **`test_upload_triggers_background_ingestion`**:
   Upload a valid markdown file; wait for background completion; verify document status is `READY` and chunks/embeddings exist in database.
2. **`test_concurrent_ingest_race_condition`**:
   Two concurrent calls to `/documents/{id}/ingest` on the same document: one returns `202 Accepted`, second returns `409 Conflict` (atomic lease).
3. **`test_corrupted_file_ingestion_fails_safely`**:
   Upload corrupted file; verify status transitions to `FAILED` and `chunks` count is 0.
4. **`test_reprocessing_failure_preserves_ready_state`**:
   Corrupt storage file for an already `READY` document and re-ingest; verify document remains `READY` with prior chunks intact.

