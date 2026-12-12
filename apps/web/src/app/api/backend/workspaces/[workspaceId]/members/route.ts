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
  WorkspaceMemberAddRequest,
  WorkspaceMemberListResponse,
  WorkspaceMemberResponse,
  WorkspaceRole,
} from "@/types/api";

export const runtime = "nodejs";
const ALLOWED_ROLES = new Set<WorkspaceRole>(["owner", "admin", "member", "viewer"]);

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
    const result = await backendFetch<WorkspaceMemberListResponse>({
      path: `/workspaces/${workspaceId}/members?skip=${skip}&limit=${limit}`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      timeoutMs: 10_000,
    });
    return noStoreJson(result.data, 200, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to list workspace members.");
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

  const userId = typeof parsed.data.user_id === "string" ? parsed.data.user_id.trim() : "";
  if (!UUID_REGEX.test(userId)) {
    return noStoreJson(
      { error: "validation_error", detail: "user_id must be a valid user UUID." },
      422
    );
  }

  let role: WorkspaceRole = "member";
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
    role = parsed.data.role as WorkspaceRole;
  }

  const body: WorkspaceMemberAddRequest = { user_id: userId, role };
  try {
    const result = await backendFetch<WorkspaceMemberResponse>({
      method: "POST",
      path: `/workspaces/${workspaceId}/members`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      body,
      timeoutMs: 10_000,
    });
    return noStoreJson(result.data, 201, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to add workspace member.");
  }
}
