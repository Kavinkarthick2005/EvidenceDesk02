import { NextRequest, NextResponse } from "next/server";
import { backendFetch } from "@/lib/api/backend-client";
import {
  backendErrorToResponse,
  noStoreJson,
  requireWorkspaceSession,
} from "@/lib/api/admin-bff";
import type { AuditLogListResponse } from "@/types/api";

export const runtime = "nodejs";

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
  const action = request.nextUrl.searchParams.get("action")?.trim() ?? "";
  const outcome = request.nextUrl.searchParams.get("outcome")?.trim() ?? "";

  const query = new URLSearchParams({ skip: String(skip), limit: String(limit) });
  if (action) {
    query.set("action", action);
  }
  if (outcome) {
    query.set("outcome", outcome);
  }

  try {
    const result = await backendFetch<AuditLogListResponse>({
      path: `/workspaces/${workspaceId}/audit-logs?${query.toString()}`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      timeoutMs: 10_000,
    });
    return noStoreJson(result.data, 200, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to retrieve workspace audit logs.");
  }
}
