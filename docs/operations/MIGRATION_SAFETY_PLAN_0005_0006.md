# EvidenceDesk — Migration Safety Plan: Alembic 0005 & 0006

## 1. Overview & Operational Scope

This document defines the formal pre-execution safety plan for upgrading the primary application database (`evidencedesk`) from migration `0004_create_embeddings_table` to migration `0006_add_chunks_full_text_search`.

> [!IMPORTANT]
> **Stage 9.1A Constraint**: No database migrations are executed during Stage 9.1A. This safety plan establishes the pre-flight checks, backup/restore procedures, compatibility evaluations, and rollback strategies required before migration execution is authorized in Stage 9.1B.

---

## 2. Dependency & Schema Change Inventory

### Revision 0005: `0005_create_evaluation_tables`
- **Down Revision**: `0004_create_embeddings_table`
- **Target Schema Changes**:
  - Creates table `evaluation_runs`:
    - Columns: `id` (UUID PK), `dataset_id` (VARCHAR 100), `dataset_version` (VARCHAR 50, nullable), `split` (VARCHAR 20), `mode` (VARCHAR 50), `status` (VARCHAR 32, default 'completed'), `schema_version` (VARCHAR 20, default '1.0.0'), `configuration` (JSONB), `provider_info` (JSONB), `summary` (JSONB), `retrieval_metrics` (JSONB, nullable), `generation_metrics` (JSONB, nullable), `failures` (JSONB), `duration_seconds` (FLOAT), `error_message` (TEXT, nullable), `created_at` (TIMESTAMPTZ, default now()), `updated_at` (TIMESTAMPTZ, default now()).
    - Indexes: `ix_evaluation_runs_dataset_id`, `ix_evaluation_runs_split`, `ix_evaluation_runs_mode`, `ix_evaluation_runs_status`, `ix_evaluation_runs_created_at`.
  - Creates table `evaluation_results`:
    - Columns: `id` (UUID PK), `run_id` (UUID FK -> `evaluation_runs.id` ON DELETE CASCADE), `case_id` (VARCHAR 64), `split` (VARCHAR 20), `question` (TEXT), `answerable` (BOOLEAN), `mode` (VARCHAR 50), `retrieval_rank` (INTEGER, nullable), `retrieval_score` (FLOAT, nullable), `max_reranker_score` (FLOAT, nullable), `answer_text` (TEXT, nullable), `is_abstained` (BOOLEAN), `abstention_reason` (VARCHAR 64, nullable), `abstention_verdict` (VARCHAR 64, nullable), `is_valid_citations` (BOOLEAN), `citation_diagnostics` (JSONB), `claim_evaluations` (JSONB), `forbidden_violations` (JSONB), `latency_seconds` (FLOAT, nullable), `error_category` (VARCHAR 64, nullable), `created_at` (TIMESTAMPTZ, default now()).
    - Indexes: `ix_evaluation_results_run_id`, `ix_evaluation_results_case_id`, `ix_evaluation_results_split`, `ix_evaluation_results_abstention_verdict`.
- **Dependent Code**:
  - Models: `apps/api/app/models/evaluation.py` (`EvaluationRun`, `EvaluationResult`, `EvaluationRunStatus`).
  - Services: `apps/api/app/services/evaluation.py` (`EvaluationService`).
  - Routes: `apps/api/app/api/routes/evaluation.py` (`GET /evaluation/runs`, `POST /evaluation/run`, `GET /evaluation/runs/{id}`).

### Revision 0006: `0006_add_chunks_full_text_search`
- **Down Revision**: `0005_create_evaluation_tables`
- **Target Schema Changes**:
  - Table altered: `chunks`
  - Added Column: `tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED`
  - Added Index: `CREATE INDEX ix_chunks_tsv ON chunks USING gin(tsv)`
- **Dependent Code**:
  - Services: `apps/api/app/services/lexical.py` (`LexicalRetrievalService.retrieve` queries `chunks.tsv @@ to_tsquery(...)` and `ts_rank_cd(chunks.tsv, ...)`).
  - Services: `apps/api/app/services/retrieval.py` (`RetrievalService` with `strategy="hybrid_rrf"` or `strategy="lexical_only"`).
  - Fusion: `apps/api/app/services/fusion.py` (`reciprocal_rank_fusion` merging dense vectors and lexical hits).

---

## 3. Migration Compatibility Assessment

1. **Data Loss Safety**:
   - Migration 0005 adds entirely new tables (`evaluation_runs`, `evaluation_results`); zero impact on existing tables.
   - Migration 0006 adds a generated stored column (`tsv`) and a GIN index on `chunks`. No columns or rows are deleted or overwritten.
2. **PostgreSQL Compatibility**:
   - `GENERATED ALWAYS AS ... STORED` requires PostgreSQL 12+. The deployment environment uses `pgvector/pgvector:0.8.0-pg16` (PostgreSQL 16), which natively supports stored generated columns and GIN indexing.
3. **Locking & Downtime Considerations**:
   - Adding a generated stored column and building a GIN index requires an `ACCESS EXCLUSIVE` lock on `chunks` during backfill.
   - On the development/initial production corpus (dozens to thousands of chunks), backfill executes in < 500ms.
   - For enterprise-scale databases (> 100,000 chunks), future migrations should decouple column generation and use `CREATE INDEX CONCURRENTLY`.

---

## 4. Database Backup & Restore Procedures

### Pre-Migration Backup Procedure
Run from the repository root on the host machine before initiating Alembic upgrade:

```bash
# 1. Create backups directory (outside source control)
mkdir -p data/backups

# 2. Dump primary application database (binary custom format)
docker exec -t evidencedesk-postgres pg_dump \
  -U evidencedesk \
  -d evidencedesk \
  -Fc > data/backups/evidencedesk_backup_pre_0005_$(date +%Y%m%d_%H%M%S).dump

# 3. Dump evaluation database (preserving Stage 8.6 benchmark runs)
docker exec -t evidencedesk-postgres pg_dump \
  -U evidencedesk \
  -d evidencedesk_eval \
  -Fc > data/backups/evidencedesk_eval_backup_$(date +%Y%m%d_%H%M%S).dump

# 4. Verify backup non-zero byte size
ls -lh data/backups/
```

### Restoration Procedure (In Case of Catastrophic Failure)
```bash
# Terminate existing connections to evidencedesk
docker exec -i evidencedesk-postgres psql -U evidencedesk -c "
  SELECT pg_terminate_backend(pid) FROM pg_stat_activity 
  WHERE datname = 'evidencedesk' AND pid <> pg_backend_pid();
"

# Restore database from backup snapshot
docker exec -i evidencedesk-postgres pg_restore \
  -U evidencedesk \
  -d evidencedesk \
  --clean \
  --if-exists \
  < data/backups/evidencedesk_backup_pre_0005_<TIMESTAMP>.dump
```

---

## 5. Pre-Migration and Post-Migration Assertions

### Pre-Migration Assertions (Must Pass Before Upgrade)
1. `SELECT version_num FROM alembic_version;` in `evidencedesk` MUST equal `'0004_create_embeddings_table'`.
2. `SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'evaluation_runs';` MUST equal `0`.
3. `SELECT COUNT(*) FROM information_schema.columns WHERE table_name = 'chunks' AND column_name = 'tsv';` MUST equal `0`.
4. Record baseline chunk and document counts:
   ```sql
   SELECT COUNT(*) AS doc_count FROM documents;
   SELECT COUNT(*) AS chunk_count FROM chunks;
   SELECT COUNT(*) AS emb_count FROM chunk_embeddings;
   ```

### Post-Migration Assertions (Must Pass After Upgrade)
1. `SELECT version_num FROM alembic_version;` MUST equal `'0006_add_chunks_full_text_search'`.
2. Tables `evaluation_runs` and `evaluation_results` exist with expected foreign keys.
3. Column `chunks.tsv` exists with data type `tsvector`.
4. Index `ix_chunks_tsv` exists in `pg_indexes`.
5. Row counts for `documents`, `chunks`, and `chunk_embeddings` MUST match pre-migration counts exactly.
6. Lexical query verification test:
   ```sql
   SELECT id, chunk_index, ts_rank(tsv, plainto_tsquery('english', 'model')) AS rank
   FROM chunks
   WHERE tsv @@ plainto_tsquery('english', 'model')
   LIMIT 3;
   ```

---

## 6. Rollback Limitations & Recovery Strategy

1. **Alembic Downgrade Sequence**:
   - `alembic downgrade 0005_create_evaluation_tables`: Drops `ix_chunks_tsv` index and `tsv` column from `chunks`.
   - `alembic downgrade 0004_create_embeddings_table`: Drops `evaluation_results` and `evaluation_runs` tables.
2. **Data Loss Limitation on Rollback**:
   - Any evaluation runs executed and stored in `evidencedesk` after applying migration 0005 will be permanently deleted upon downgrade.
   - Core document catalog (`documents`, `chunks`, `chunk_embeddings`) is unaffected by downgrade.
3. **Recovery Strategy**:
   - In case of unexpected DDL interruption, PostgreSQL transactions ensure that a failed migration statement aborts completely without leaving the schema in a corrupted intermediate state.
   - If Alembic version table becomes desynchronized, restore from backup dump or synchronize version pointer via `alembic stamp`.

