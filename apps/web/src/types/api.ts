/**
 * Typed backend API contracts derived from the frozen EvidenceDesk FastAPI OpenAPI schema.
 */

export interface HealthResponse {
  status: string;
  app: string;
  environment: string;
  version: string;
}

export interface ReadinessResponse {
  status: string;
  database: string;
  app: string;
  environment: string;
  version: string;
}

export interface WorkspaceResponse {
  id: string;
  name: string;
  slug: string;
  created_by_user_id: string | null;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceListResponse {
  items: WorkspaceResponse[];
  total: number;
  skip?: number;
  limit?: number;
}

export type DocumentStatus = "uploaded" | "processing" | "ready" | "failed";

export interface DocumentResponse {
  id: string;
  original_filename: string;
  content_type: string;
  size_bytes: number;
  sha256: string;
  status: DocumentStatus;
  created_at: string;
  updated_at: string;
  workspace_id?: string | null;
  created_by_user_id?: string | null;
}

export interface DocumentListResponse {
  items: DocumentResponse[];
  total: number;
  skip?: number;
  limit?: number;
}

export interface DocumentDeleteResponse {
  id: string;
  status: string;
  message: string;
}

export type IngestionJobStatus =
  | "queued"
  | "running"
  | "retry_wait"
  | "succeeded"
  | "failed"
  | "cancelled";

export interface IngestionJobPublicStatus {
  id: string;
  document_id: string;
  workspace_id: string;
  status: IngestionJobStatus;
  attempt_count: number;
  max_attempts: number;
  error_code: string | null;
  next_run_at: string;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface DocumentIngestionStatusResponse {
  document_id: string;
  document_status: DocumentStatus;
  job: IngestionJobPublicStatus | null;
}

export type RetrievalStrategy = "dense_only" | "lexical_only" | "hybrid_rrf";

export interface QARequest {
  query: string;
  top_k?: number;
  document_ids?: string[] | null;
  score_threshold?: number | null;
  strategy?: RetrievalStrategy | null;
  rerank?: boolean | null;
  fusion_alpha?: number | null;
  reranker_abstention_threshold?: number | null;
}

export interface QACitation {
  marker: string;
  marker_id: number;
  chunk_id: string;
  document_id: string;
  document_filename: string;
  chunk_index: number;
  text: string;
  score: number;
  page_number?: number | null;
  page_numbers?: number[];
  heading?: string | null;
}

export interface QAResponse {
  query: string;
  answer: string;
  is_abstained: boolean;
  abstention_reason: string | null;
  abstention_tier: string | null;
  reranker_abstention_threshold?: number | null;
  coarse_gate_enabled?: boolean;
  has_citations: boolean;
  is_valid_citations: boolean;
  citations: QACitation[];
}

export interface ApiErrorPayload {
  error?: string;
  detail?: unknown;
  request_id?: string | null;
}

export interface SessionInfoResponse {
  authenticated: boolean;
  workspace: WorkspaceResponse | null;
  workspaces: WorkspaceResponse[];
  expires_at: string | null;
  key_prefix?: string | null;
  request_id?: string | null;
}

export type WorkspaceRole = "owner" | "admin" | "member" | "viewer";

export interface WorkspaceUpdateRequest {
  name?: string | null;
  is_active?: boolean | null;
}

export interface WorkspaceMemberResponse {
  id: string;
  workspace_id: string;
  user_id: string;
  role: WorkspaceRole | string;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceMemberListResponse {
  items: WorkspaceMemberResponse[];
  total: number;
  skip?: number;
  limit?: number;
}

export interface WorkspaceMemberAddRequest {
  user_id: string;
  role?: WorkspaceRole;
}

export interface WorkspaceMemberUpdateRequest {
  role?: WorkspaceRole | null;
  is_active?: boolean | null;
}

export interface APIKeyCreateRequest {
  name: string;
  scopes: string[];
  user_id?: string | null;
  expires_at?: string | null;
}

export interface APIKeyCreateResponse {
  id: string;
  key: string;
  key_prefix: string;
  name: string;
  user_id: string;
  workspace_id: string;
  scopes: string[];
  expires_at: string | null;
  created_at: string;
}

export interface APIKeyMetadataResponse {
  id: string;
  key_prefix: string;
  name: string;
  user_id: string;
  workspace_id: string;
  scopes: string[];
  is_active: boolean;
  expires_at: string | null;
  revoked_at: string | null;
  last_used_at: string | null;
  replaced_by_key_id: string | null;
  created_at: string;
  session_invalidated?: boolean;
}

export interface APIKeyListResponse {
  items: APIKeyMetadataResponse[];
  total: number;
  skip?: number;
  limit?: number;
}

export interface APIKeyRotateRequest {
  name?: string | null;
  grace_period_seconds?: number;
  expires_at?: string | null;
}

export interface AuditLogResponse {
  id: string;
  workspace_id: string | null;
  actor_user_id: string | null;
  actor_api_key_id: string | null;
  action: string;
  target_type: string;
  target_id: string | null;
  outcome: string;
  request_id: string | null;
  details: Record<string, unknown>;
  created_at: string;
}

export interface AuditLogListResponse {
  items: AuditLogResponse[];
  total: number;
  skip?: number;
  limit?: number;
}

export interface BackendHealthSummary {
  reachable: boolean;
  health: HealthResponse | null;
  readiness: ReadinessResponse | null;
  readiness_status_code: number | null;
  error_message: string | null;
  request_id: string | null;
}
