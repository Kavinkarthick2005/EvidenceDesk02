import { NextRequest, NextResponse } from "next/server";
import { backendFetch } from "@/lib/api/backend-client";
import {
  backendErrorToResponse,
  noStoreJson,
  readBoundedJsonObject,
  requireWorkspaceSession,
  UUID_REGEX,
} from "@/lib/api/admin-bff";
import type {
  APIKeyCreateRequest,
  APIKeyCreateResponse,
  APIKeyListResponse,
} from "@/types/api";

export const runtime = "nodejs";

const ALLOWED_SCOPES = new Set([
  "documents:read",
  "documents:write",
  "documents:delete",
  "qa:answer",
  "evaluation:read",
  "evaluation:write",
  "workspace:read",
  "workspace:admin",
  "members:read",
  "members:write",
  "api_keys:read",
  "api_keys:write",
  "audit:read",
]);

export async function GET(
  request: NextRequest,
  context: { params: Promise<{ workspaceId: string }> }
): Promise<NextResponse> {
  const { workspaceId } = await context.params;
  const auth = requireWorkspaceSession(request, workspaceId);
  if ("error" in auth) {
    return auth.error;
  }

  const skip = Math.max(0, Number.parseInt(request.nextUrl.searchParams.get("skip") ?? "0", 10) || 0);
  const limit = Math.min(200, Math.max(1, Number.parseInt(request.nextUrl.searchParams.get("limit") ?? "50", 10) || 50));

  try {
    const result = await backendFetch<APIKeyListResponse>({
      path: `/workspaces/${workspaceId}/api-keys?skip=${skip}&limit=${limit}`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      timeoutMs: 10_000,
    });
    return noStoreJson(result.data, 200, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to list API keys.");
  }
}

export async function POST(
  request: NextRequest,
  context: { params: Promise<{ workspaceId: string }> }
): Promise<NextResponse> {
  const { workspaceId } = await context.params;
  const auth = requireWorkspaceSession(request, workspaceId, { mutation: true });
  if ("error" in auth) {
    return auth.error;
  }

  const parsed = await readBoundedJsonObject(request);
  if ("error" in parsed) {
    return parsed.error;
  }

  const name = typeof parsed.data.name === "string" ? parsed.data.name.trim() : "";
  if (name.length < 1 || name.length > 100) {
    return noStoreJson(
      { error: "validation_error", detail: "Key name must be 1–100 characters." },
      422
    );
  }

  const rawScopes = parsed.data.scopes;
  if (!Array.isArray(rawScopes) || rawScopes.length === 0) {
    return noStoreJson(
      { error: "validation_error", detail: "At least one scope must be selected." },
      422
    );
  }
  const scopes: string[] = [];
  for (const s of rawScopes) {
    if (typeof s !== "string" || !ALLOWED_SCOPES.has(s)) {
      return noStoreJson(
        { error: "validation_error", detail: `Unsupported or disallowed scope: "${String(s)}".` },
        422
      );
    }
    scopes.push(s);
  }

  let userId: string | null = null;
  if (parsed.data.user_id !== undefined && parsed.data.user_id !== null && parsed.data.user_id !== "") {
    if (typeof parsed.data.user_id !== "string" || !UUID_REGEX.test(parsed.data.user_id)) {
      return noStoreJson({ error: "validation_error", detail: "Invalid target user_id UUID." }, 422);
    }
    userId = parsed.data.user_id;
  }

  let expiresAt: string | null = null;
  if (parsed.data.expires_at !== undefined && parsed.data.expires_at !== null && parsed.data.expires_at !== "") {
    if (typeof parsed.data.expires_at !== "string" || Number.isNaN(Date.parse(parsed.data.expires_at))) {
      return noStoreJson({ error: "validation_error", detail: "expires_at must be a valid ISO timestamp." }, 422);
    }
    expiresAt = parsed.data.expires_at;
  }

  const body: APIKeyCreateRequest = {
    name,
    scopes,
    user_id: userId,
    expires_at: expiresAt,
  };

  try {
    const result = await backendFetch<APIKeyCreateResponse>({
      method: "POST",
      path: `/workspaces/${workspaceId}/api-keys`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      body,
      timeoutMs: 10_000,
    });
    return noStoreJson(result.data, 201, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to issue API key.");
  }
}
