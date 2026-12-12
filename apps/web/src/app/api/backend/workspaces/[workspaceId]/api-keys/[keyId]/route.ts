import { NextRequest, NextResponse } from "next/server";
import { clearSessionCookie, deleteSession } from "@/lib/auth/session";
import { BackendApiError, backendFetch } from "@/lib/api/backend-client";
import {
  backendErrorToResponse,
  noStoreJson,
  requireWorkspaceSession,
  UUID_REGEX,
} from "@/lib/api/admin-bff";
import type { APIKeyMetadataResponse, WorkspaceResponse } from "@/types/api";

export const runtime = "nodejs";

export async function DELETE(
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

  try {
    const result = await backendFetch<APIKeyMetadataResponse>({
      method: "DELETE",
      path: `/workspaces/${workspaceId}/api-keys/${keyId}`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      timeoutMs: 10_000,
    });

    // key_prefix is indexed (not unique) in PostgreSQL; confirm 401 authoritatively when prefix matches.
    let isCurrentSessionKey = false;
    if (auth.session.keyPrefix && result.data.key_prefix === auth.session.keyPrefix) {
      try {
        await backendFetch<WorkspaceResponse>({
          path: `/workspaces/${workspaceId}`,
          apiKey: auth.session.apiKey,
          workspaceId: auth.session.workspaceId,
          requestId: result.requestId,
          timeoutMs: 5_000,
        });
      } catch (probeErr) {
        if (probeErr instanceof BackendApiError && probeErr.status === 401) {
          isCurrentSessionKey = true;
        }
      }
    }
    const response = noStoreJson(
      { ...result.data, session_invalidated: isCurrentSessionKey },
      200,
      { "X-Request-ID": result.requestId }
    );

    if (isCurrentSessionKey) {
      deleteSession(auth.session.id);
      clearSessionCookie(response, request);
    }

    return response;
  } catch (err) {
    return backendErrorToResponse(err, "Failed to revoke API key.");
  }
}
