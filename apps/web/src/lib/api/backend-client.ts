import "server-only";
import crypto from "node:crypto";
import { getApiBaseUrl } from "@/lib/config/env";
import type {
  ApiErrorPayload,
  BackendHealthSummary,
  DocumentListResponse,
  HealthResponse,
  ReadinessResponse,
  WorkspaceListResponse,
  WorkspaceResponse,
} from "@/types/api";

if (typeof window !== "undefined" && !process.env.VITEST) {
  throw new Error("apps/web/src/lib/api/backend-client.ts is server-only.");
}

/**
 * 95s client deadline exceeds the backend's 90s QA_OVERALL_TIMEOUT_SECONDS
 * so the backend returns structured 504/503 responses instead of premature client aborts.
 */
const DEFAULT_REQUEST_TIMEOUT_MS = 95_000;
const HEALTH_REQUEST_TIMEOUT_MS = 5_000;

export class BackendApiError extends Error {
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
    this.name = "BackendApiError";
    this.status = params.status;
    this.code = params.code;
    this.requestId = params.requestId ?? null;
    this.retryAfter = params.retryAfter ?? null;
  }
}

export function sanitizeErrorMessage(status: number, payload: ApiErrorPayload | null): {
  code: string;
  message: string;
} {
  const rawDetail =
    typeof payload?.detail === "string"
      ? payload.detail
      : Array.isArray(payload?.detail)
        ? "Request validation failed."
        : null;

  switch (status) {
    case 401:
      return {
        code: "unauthorized",
        message: rawDetail || "API key is missing, invalid, expired, or revoked.",
      };
    case 403:
      return {
        code: "forbidden",
        message: rawDetail || "Insufficient permissions or workspace mismatch.",
      };
    case 404:
      return {
        code: "not_found",
        message: rawDetail || "Requested resource was not found in this workspace.",
      };
    case 413:
      return {
        code: "payload_too_large",
        message: rawDetail || "Uploaded file exceeds maximum allowed size.",
      };
    case 422:
      return {
        code: "validation_error",
        message: rawDetail || "Submitted input failed backend validation.",
      };
    case 429:
      return {
        code: "rate_limited",
        message: rawDetail || "Rate limit exceeded. Please retry after the backoff period.",
      };
    case 503:
      return {
        code: "service_unavailable",
        message: rawDetail || "Backend service or generation slot is temporarily unavailable.",
      };
    case 504:
      return {
        code: "gateway_timeout",
        message: rawDetail || "Backend request timed out before completion.",
      };
    case 507:
      return {
        code: "insufficient_storage",
        message: rawDetail || "Backend storage headroom is insufficient.",
      };
    default:
      return {
        code: payload?.error || `http_${status}`,
        message:
          status >= 500
            ? "An unexpected backend error occurred."
            : rawDetail || `Request failed with status ${status}.`,
      };
  }
}

export interface BackendRequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE";
  path: string;
  apiKey?: string;
  workspaceId?: string | null;
  requestId?: string | null;
  body?: unknown;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export async function backendFetch<T>(options: BackendRequestOptions): Promise<{
  data: T;
  status: number;
  requestId: string;
}> {
  const baseUrl = getApiBaseUrl();
  const requestId = options.requestId?.trim() || crypto.randomUUID();
  const headers = new Headers();
  headers.set("Accept", "application/json");
  headers.set("X-Request-ID", requestId);

  if (options.apiKey) {
    headers.set("Authorization", `Bearer ${options.apiKey}`);
  }
  if (options.workspaceId) {
    headers.set("X-Workspace-Id", options.workspaceId);
  }
  if (options.body !== undefined) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    const timeoutSignal = AbortSignal.timeout(options.timeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS);
    const signal = options.signal
      ? AbortSignal.any([options.signal, timeoutSignal])
      : timeoutSignal;
    response = await fetch(`${baseUrl}${options.path}`, {
      method: options.method ?? "GET",
      headers,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
      cache: "no-store",
      signal,
    });
  } catch (err) {
    const isAbort = err instanceof Error && err.name === "AbortError";
    const isTimeout = err instanceof Error && err.name === "TimeoutError";
    throw new BackendApiError({
      status: isTimeout ? 504 : isAbort ? 499 : 503,
      code: isTimeout ? "gateway_timeout" : isAbort ? "aborted" : "backend_unreachable",
      message: isTimeout
        ? "Backend request timed out."
        : isAbort
          ? "Request cancelled."
          : "Cannot reach the EvidenceDesk backend service.",
      requestId,
    });
  }

  const responseRequestId = response.headers.get("x-request-id") || requestId;
  const retryAfter = response.headers.get("retry-after");

  let parsedBody: unknown = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    try {
      parsedBody = await response.json();
    } catch {
      parsedBody = null;
    }
  }

  if (!response.ok) {
    const sanitized = sanitizeErrorMessage(
      response.status,
      (parsedBody as ApiErrorPayload | null) ?? null
    );
    throw new BackendApiError({
      status: response.status,
      code: sanitized.code,
      message: sanitized.message,
      requestId: responseRequestId,
      retryAfter,
    });
  }

  return {
    data: parsedBody as T,
    status: response.status,
    requestId: responseRequestId,
  };
}

export async function fetchBackendHealthSummary(
  requestId?: string | null
): Promise<BackendHealthSummary> {
  const correlationId = requestId?.trim() || crypto.randomUUID();
  const baseUrl = getApiBaseUrl();

  try {
    const [healthRes, readyRes] = await Promise.all([
      fetch(`${baseUrl}/health`, {
        headers: { "X-Request-ID": correlationId },
        cache: "no-store",
        signal: AbortSignal.timeout(HEALTH_REQUEST_TIMEOUT_MS),
      }),
      fetch(`${baseUrl}/ready`, {
        headers: { "X-Request-ID": correlationId },
        cache: "no-store",
        signal: AbortSignal.timeout(HEALTH_REQUEST_TIMEOUT_MS),
      }),
    ]);

    const health = healthRes.ok ? ((await healthRes.json()) as HealthResponse) : null;
    let readiness: ReadinessResponse | null = null;
    try {
      readiness = (await readyRes.json()) as ReadinessResponse;
    } catch {
      readiness = null;
    }

    return {
      reachable: true,
      health,
      readiness,
      readiness_status_code: readyRes.status,
      error_message: readyRes.ok ? null : "Backend readiness check reported degraded state.",
      request_id: readyRes.headers.get("x-request-id") || correlationId,
    };
  } catch {
    return {
      reachable: false,
      health: null,
      readiness: null,
      readiness_status_code: null,
      error_message: "EvidenceDesk backend is unreachable.",
      request_id: correlationId,
    };
  }
}

export async function validateWorkspaceCredentials(params: {
  apiKey: string;
  workspaceId?: string | null;
  requestId?: string | null;
}): Promise<{
  workspace: WorkspaceResponse;
  workspaces: WorkspaceResponse[];
  requestId: string;
}> {
  // Validate key and retrieve accessible workspace list from backend.
  const wsRes = await backendFetch<WorkspaceListResponse>({
    path: "/workspaces?limit=50",
    apiKey: params.apiKey,
    workspaceId: params.workspaceId,
    requestId: params.requestId,
    timeoutMs: 10_000,
  });

  const workspaces = wsRes.data.items;
  let selected: WorkspaceResponse | undefined;

  if (params.workspaceId) {
    selected = workspaces.find((w) => w.id === params.workspaceId);
    if (!selected) {
      // Explicitly verify single-workspace access so cross-workspace mismatches return 403/404.
      const single = await backendFetch<WorkspaceResponse>({
        path: `/workspaces/${encodeURIComponent(params.workspaceId)}`,
        apiKey: params.apiKey,
        workspaceId: params.workspaceId,
        requestId: wsRes.requestId,
        timeoutMs: 10_000,
      });
      selected = single.data;
    }
  } else {
    selected = workspaces[0];
  }

  if (!selected) {
    throw new BackendApiError({
      status: 403,
      code: "no_workspace",
      message: "No accessible workspace was found for this API key.",
      requestId: wsRes.requestId,
    });
  }

  // Also verify document listing works for the resolved workspace context.
  const docProbe = await backendFetch<DocumentListResponse>({
    path: "/documents?limit=1",
    apiKey: params.apiKey,
    workspaceId: selected.id,
    requestId: wsRes.requestId,
    timeoutMs: 10_000,
  });

  return {
    workspace: selected,
    workspaces: workspaces.length > 0 ? workspaces : [selected],
    requestId: docProbe.requestId,
  };
}
