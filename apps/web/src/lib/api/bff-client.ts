import type {
  APIKeyCreateRequest,
  APIKeyCreateResponse,
  APIKeyListResponse,
  APIKeyMetadataResponse,
  APIKeyRotateRequest,
  AuditLogListResponse,
  BackendHealthSummary,
  DocumentDeleteResponse,
  DocumentIngestionStatusResponse,
  DocumentListResponse,
  DocumentResponse,
  DocumentStatus,
  QARequest,
  QAResponse,
  SessionInfoResponse,
  WorkspaceListResponse,
  WorkspaceMemberAddRequest,
  WorkspaceMemberListResponse,
  WorkspaceMemberResponse,
  WorkspaceMemberUpdateRequest,
  WorkspaceResponse,
  WorkspaceUpdateRequest,
} from "@/types/api";

export class BffClientError extends Error {
  public readonly status: number;
  public readonly code: string;
  public readonly requestId: string | null;
  public readonly retryAfter: string | null;

  constructor(params: {
    status: number;
    code: string;
    message: string;
    requestId?: string | null;
    retryAfter?: string | null;
  }) {
    super(params.message);
    this.name = "BffClientError";
    this.status = params.status;
    this.code = params.code;
    this.requestId = params.requestId ?? null;
    this.retryAfter = params.retryAfter ?? null;
  }
}

async function bffFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    cache: "no-store",
    credentials: "same-origin",
  });
  const requestId = response.headers.get("x-request-id");
  const retryAfter = response.headers.get("retry-after");

  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const rec = (payload && typeof payload === "object" ? payload : {}) as Record<
      string,
      unknown
    >;
    throw new BffClientError({
      status: response.status,
      code: typeof rec.error === "string" ? rec.error : `http_${response.status}`,
      message:
        typeof rec.detail === "string"
          ? rec.detail
          : `Request failed with status ${response.status}.`,
      requestId: typeof rec.request_id === "string" ? rec.request_id : requestId,
      retryAfter,
    });
  }

  return payload as T;
}

export function fetchBffHealth(): Promise<BackendHealthSummary> {
  return bffFetch<BackendHealthSummary>("/api/backend/health");
}

export function fetchBffSession(): Promise<SessionInfoResponse> {
  return bffFetch<SessionInfoResponse>("/api/auth/session");
}

export function connectBffSession(params: {
  api_key: string;
  workspace_id?: string | null;
}): Promise<SessionInfoResponse> {
  return bffFetch<SessionInfoResponse>("/api/auth/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export function disconnectBffSession(): Promise<{ authenticated: boolean }> {
  return bffFetch<{ authenticated: boolean }>("/api/auth/session", {
    method: "DELETE",
  });
}

export function fetchBffDocuments(
  skip = 0,
  limit = 50,
  status?: DocumentStatus | ""
): Promise<DocumentListResponse> {
  const params = new URLSearchParams({
    skip: String(skip),
    limit: String(limit),
  });
  if (status) {
    params.set("status", status);
  }
  return bffFetch<DocumentListResponse>(`/api/backend/documents?${params.toString()}`);
}

export function fetchBffDocument(documentId: string): Promise<DocumentResponse> {
  return bffFetch<DocumentResponse>(`/api/backend/documents/${encodeURIComponent(documentId)}`);
}

export function deleteBffDocument(documentId: string): Promise<DocumentDeleteResponse> {
  return bffFetch<DocumentDeleteResponse>(
    `/api/backend/documents/${encodeURIComponent(documentId)}`,
    { method: "DELETE" }
  );
}

export function triggerBffIngestion(documentId: string): Promise<DocumentResponse> {
  return bffFetch<DocumentResponse>(
    `/api/backend/documents/${encodeURIComponent(documentId)}/ingest`,
    { method: "POST" }
  );
}

export function fetchBffIngestionStatus(
  documentId: string
): Promise<DocumentIngestionStatusResponse> {
  return bffFetch<DocumentIngestionStatusResponse>(
    `/api/backend/documents/${encodeURIComponent(documentId)}/ingestion`
  );
}

export function fetchBffWorkspaces(): Promise<WorkspaceListResponse> {
  return bffFetch<WorkspaceListResponse>("/api/backend/workspaces");
}

export async function askBffQuestion(
  payload: QARequest,
  signal?: AbortSignal
): Promise<{ data: QAResponse; requestId: string | null }> {
  const response = await fetch("/api/backend/qa/answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    cache: "no-store",
    credentials: "same-origin",
    signal,
  });

  const requestId = response.headers.get("x-request-id");
  const retryAfter = response.headers.get("retry-after");

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    const rec = (body && typeof body === "object" ? body : {}) as Record<string, unknown>;
    throw new BffClientError({
      status: response.status,
      code: typeof rec.error === "string" ? rec.error : `http_${response.status}`,
      message:
        typeof rec.detail === "string"
          ? rec.detail
          : `Request failed with status ${response.status}.`,
      requestId: typeof rec.request_id === "string" ? rec.request_id : requestId,
      retryAfter,
    });
  }

  return {
    data: body as QAResponse,
    requestId,
  };
}

export function updateBffWorkspace(
  workspaceId: string,
  payload: WorkspaceUpdateRequest
): Promise<WorkspaceResponse> {
  return bffFetch<WorkspaceResponse>(`/api/backend/workspaces/${encodeURIComponent(workspaceId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchBffMembers(
  workspaceId: string,
  skip = 0,
  limit = 50
): Promise<WorkspaceMemberListResponse> {
  return bffFetch<WorkspaceMemberListResponse>(
    `/api/backend/workspaces/${encodeURIComponent(workspaceId)}/members?skip=${skip}&limit=${limit}`
  );
}

export function addBffMember(
  workspaceId: string,
  payload: WorkspaceMemberAddRequest
): Promise<WorkspaceMemberResponse> {
  return bffFetch<WorkspaceMemberResponse>(
    `/api/backend/workspaces/${encodeURIComponent(workspaceId)}/members`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function updateBffMember(
  workspaceId: string,
  userId: string,
  payload: WorkspaceMemberUpdateRequest
): Promise<WorkspaceMemberResponse> {
  return bffFetch<WorkspaceMemberResponse>(
    `/api/backend/workspaces/${encodeURIComponent(workspaceId)}/members/${encodeURIComponent(userId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function revokeBffMember(
  workspaceId: string,
  userId: string
): Promise<WorkspaceMemberResponse> {
  return bffFetch<WorkspaceMemberResponse>(
    `/api/backend/workspaces/${encodeURIComponent(workspaceId)}/members/${encodeURIComponent(userId)}`,
    { method: "DELETE" }
  );
}

export function fetchBffApiKeys(
  workspaceId: string,
  skip = 0,
  limit = 50
): Promise<APIKeyListResponse> {
  return bffFetch<APIKeyListResponse>(
    `/api/backend/workspaces/${encodeURIComponent(workspaceId)}/api-keys?skip=${skip}&limit=${limit}`
  );
}

export function createBffApiKey(
  workspaceId: string,
  payload: APIKeyCreateRequest
): Promise<APIKeyCreateResponse> {
  return bffFetch<APIKeyCreateResponse>(
    `/api/backend/workspaces/${encodeURIComponent(workspaceId)}/api-keys`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function revokeBffApiKey(
  workspaceId: string,
  keyId: string
): Promise<APIKeyMetadataResponse> {
  return bffFetch<APIKeyMetadataResponse>(
    `/api/backend/workspaces/${encodeURIComponent(workspaceId)}/api-keys/${encodeURIComponent(keyId)}`,
    { method: "DELETE" }
  );
}

export function rotateBffApiKey(
  workspaceId: string,
  keyId: string,
  payload: APIKeyRotateRequest
): Promise<APIKeyCreateResponse> {
  return bffFetch<APIKeyCreateResponse>(
    `/api/backend/workspaces/${encodeURIComponent(workspaceId)}/api-keys/${encodeURIComponent(keyId)}/rotate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function fetchBffAuditLogs(params: {
  workspaceId: string;
  skip?: number;
  limit?: number;
  action?: string;
  outcome?: string;
}): Promise<AuditLogListResponse> {
  const qs = new URLSearchParams({
    skip: String(params.skip ?? 0),
    limit: String(params.limit ?? 50),
  });
  if (params.action) {
    qs.set("action", params.action);
  }
  if (params.outcome) {
    qs.set("outcome", params.outcome);
  }
  return bffFetch<AuditLogListResponse>(
    `/api/backend/workspaces/${encodeURIComponent(params.workspaceId)}/audit-logs?${qs.toString()}`
  );
}

export interface UploadProgressEvent {
  loaded: number;
  total: number;
  percent: number | null;
}

export function uploadBffDocument(params: {
  file: File;
  autoIngest: boolean;
  signal?: AbortSignal;
  onProgress?: (progress: UploadProgressEvent) => void;
}): Promise<DocumentResponse> {
  return new Promise<DocumentResponse>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const formData = new FormData();
    formData.append("file", params.file, params.file.name);

    const onAbort = () => {
      xhr.abort();
    };
    if (params.signal) {
      if (params.signal.aborted) {
        reject(
          new BffClientError({
            status: 0,
            code: "aborted",
            message: "Upload cancelled.",
          })
        );
        return;
      }
      params.signal.addEventListener("abort", onAbort, { once: true });
    }

    xhr.upload.addEventListener("progress", (evt) => {
      if (!params.onProgress) {
        return;
      }
      if (evt.lengthComputable && evt.total > 0) {
        params.onProgress({
          loaded: evt.loaded,
          total: evt.total,
          percent: Math.min(100, Math.round((evt.loaded / evt.total) * 100)),
        });
      } else {
        params.onProgress({
          loaded: evt.loaded,
          total: 0,
          percent: null,
        });
      }
    });

    xhr.addEventListener("load", () => {
      params.signal?.removeEventListener("abort", onAbort);
      const requestId = xhr.getResponseHeader("x-request-id");
      const retryAfter = xhr.getResponseHeader("retry-after");

      let payload: unknown = null;
      try {
        payload = JSON.parse(xhr.responseText || "null");
      } catch {
        payload = null;
      }

      if (xhr.status >= 200 && xhr.status < 300 && payload) {
        resolve(payload as DocumentResponse);
        return;
      }

      const rec = (payload && typeof payload === "object" ? payload : {}) as Record<
        string,
        unknown
      >;
      reject(
        new BffClientError({
          status: xhr.status || 500,
          code: typeof rec.error === "string" ? rec.error : `http_${xhr.status || 500}`,
          message:
            typeof rec.detail === "string"
              ? rec.detail
              : `Upload failed with status ${xhr.status || 500}.`,
          requestId: typeof rec.request_id === "string" ? rec.request_id : requestId,
          retryAfter,
        })
      );
    });

    xhr.addEventListener("error", () => {
      params.signal?.removeEventListener("abort", onAbort);
      reject(
        new BffClientError({
          status: 503,
          code: "network_error",
          message: "Network interruption during upload. Refresh the document list before retrying.",
        })
      );
    });

    xhr.addEventListener("abort", () => {
      params.signal?.removeEventListener("abort", onAbort);
      reject(
        new BffClientError({
          status: 0,
          code: "aborted",
          message: "Upload cancelled.",
        })
      );
    });

    xhr.open("POST", `/api/backend/documents?auto_ingest=${params.autoIngest ? "true" : "false"}`);
    xhr.withCredentials = true;
    xhr.send(formData);
  });
}
