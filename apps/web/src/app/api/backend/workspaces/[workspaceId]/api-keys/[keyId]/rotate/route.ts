import { NextRequest, NextResponse } from "next/server";
import { backendFetch } from "@/lib/api/backend-client";
import {
  backendErrorToResponse,
  noStoreJson,
  readBoundedJsonObject,
  requireWorkspaceSession,
  UUID_REGEX,
} from "@/lib/api/admin-bff";
import type { APIKeyCreateResponse, APIKeyRotateRequest } from "@/types/api";

export const runtime = "nodejs";

export async function POST(
  request: NextRequest,
  context: { params: Promise<{ workspaceId: string; keyId: string }> }
): Promise<NextResponse> {
  const { workspaceId, keyId } = await context.params;
  const auth = requireWorkspaceSession(request, workspaceId, { mutation: true });
  if ("error" in auth) {
    return auth.error;
  }
  if (!UUID_REGEX.test(keyId)) {
    return noStoreJson({ error: "validation_error", detail: "Invalid key UUID." }, 422);
  }

  const parsed = await readBoundedJsonObject(request);
  if ("error" in parsed) {
    return parsed.error;
  }

  const body: APIKeyRotateRequest = {};
  if (parsed.data.name !== undefined && parsed.data.name !== null && parsed.data.name !== "") {
    if (
      typeof parsed.data.name !== "string" ||
      parsed.data.name.trim().length < 1 ||
      parsed.data.name.trim().length > 100
    ) {
      return noStoreJson(
        { error: "validation_error", detail: "Replacement key name must be 1–100 characters." },
        422
      );
    }
    body.name = parsed.data.name.trim();
  }

  if (parsed.data.grace_period_seconds !== undefined && parsed.data.grace_period_seconds !== null) {
    const g = parsed.data.grace_period_seconds;
    if (typeof g !== "number" || !Number.isInteger(g) || g < 0 || g > 3600) {
      return noStoreJson(
        {
          error: "validation_error",
          detail: "grace_period_seconds must be an integer between 0 and 3600.",
        },
        422
      );
    }
    body.grace_period_seconds = g;
  }

  if (parsed.data.expires_at !== undefined && parsed.data.expires_at !== null && parsed.data.expires_at !== "") {
    if (typeof parsed.data.expires_at !== "string" || Number.isNaN(Date.parse(parsed.data.expires_at))) {
      return noStoreJson({ error: "validation_error", detail: "expires_at must be a valid ISO timestamp." }, 422);
    }
    body.expires_at = parsed.data.expires_at;
  }

  try {
    const result = await backendFetch<APIKeyCreateResponse>({
      method: "POST",
      path: `/workspaces/${workspaceId}/api-keys/${keyId}/rotate`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      body,
      timeoutMs: 10_000,
    });
    return noStoreJson(result.data, 200, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to rotate API key.");
  }
}
