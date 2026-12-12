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
  WorkspaceMemberResponse,
  WorkspaceMemberUpdateRequest,
  WorkspaceRole,
} from "@/types/api";

export const runtime = "nodejs";
const ALLOWED_ROLES = new Set<WorkspaceRole>(["owner", "admin", "member", "viewer"]);

export async function PATCH(
  request: NextRequest,
  context: { params: Promise<{ workspaceId: string; userId: string }> }
): Promise<NextResponse> {
  const { workspaceId, userId } = await context.params;
  const auth = requireWorkspaceSession(request, workspaceId, { mutation: true });
  if ("error" in auth) {
    return auth.error;
  }
  if (!UUID_REGEX.test(userId)) {
    return noStoreJson({ error: "validation_error", detail: "Invalid user UUID." }, 422);
  }

  const parsed = await readBoundedJsonObject(request);
  if ("error" in parsed) {
    return parsed.error;
  }

  const body: WorkspaceMemberUpdateRequest = {};
  if (parsed.data.role !== undefined && parsed.data.role !== null) {
    if (
      typeof parsed.data.role !== "string" ||
      !ALLOWED_ROLES.has(parsed.data.role as WorkspaceRole)
    ) {
      return noStoreJson(
        { error: "validation_error", detail: "role must be owner, admin, member, or viewer." },
        422
      );
    }
    body.role = parsed.data.role as WorkspaceRole;
  }
  if (parsed.data.is_active !== undefined && parsed.data.is_active !== null) {
    if (typeof parsed.data.is_active !== "boolean") {
      return noStoreJson({ error: "validation_error", detail: "is_active must be boolean." }, 422);
    }
    body.is_active = parsed.data.is_active;
  }

  try {
    const result = await backendFetch<WorkspaceMemberResponse>({
      method: "PATCH",
      path: `/workspaces/${workspaceId}/members/${userId}`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      body,
      timeoutMs: 10_000,
    });
    return noStoreJson(result.data, 200, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to update workspace member.");
  }
}

export async function DELETE(
  request: NextRequest,
  context: { params: Promise<{ workspaceId: string; userId: string }> }
): Promise<NextResponse> {
  const { workspaceId, userId } = await context.params;
  const auth = requireWorkspaceSession(request, workspaceId, { mutation: true });
  if ("error" in auth) {
    return auth.error;
  }
  if (!UUID_REGEX.test(userId)) {
    return noStoreJson({ error: "validation_error", detail: "Invalid user UUID." }, 422);
  }

  try {
    const result = await backendFetch<WorkspaceMemberResponse>({
      method: "DELETE",
      path: `/workspaces/${workspaceId}/members/${userId}`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      timeoutMs: 10_000,
    });
    return noStoreJson(result.data, 200, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to revoke workspace membership.");
  }
}
