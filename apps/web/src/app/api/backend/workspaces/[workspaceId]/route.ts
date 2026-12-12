import { NextRequest, NextResponse } from "next/server";
import { backendFetch } from "@/lib/api/backend-client";
import {
  backendErrorToResponse,
  noStoreJson,
  readBoundedJsonObject,
  requireWorkspaceSession,
} from "@/lib/api/admin-bff";
import type { WorkspaceResponse, WorkspaceUpdateRequest } from "@/types/api";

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

  try {
    const result = await backendFetch<WorkspaceResponse>({
      path: `/workspaces/${workspaceId}`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      timeoutMs: 10_000,
    });
    return noStoreJson(result.data, 200, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to retrieve workspace metadata.");
  }
}

export async function PATCH(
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

  const payload: WorkspaceUpdateRequest = {};
  if (parsed.data.name !== undefined && parsed.data.name !== null) {
    if (
      typeof parsed.data.name !== "string" ||
      parsed.data.name.trim().length < 1 ||
      parsed.data.name.trim().length > 255
    ) {
      return noStoreJson(
        { error: "validation_error", detail: "Workspace name must be 1–255 characters." },
        422
      );
    }
    payload.name = parsed.data.name.trim();
  }
  if (parsed.data.is_active !== undefined && parsed.data.is_active !== null) {
    if (typeof parsed.data.is_active !== "boolean") {
      return noStoreJson(
        { error: "validation_error", detail: "is_active must be a boolean." },
        422
      );
    }
    payload.is_active = parsed.data.is_active;
  }

  try {
    const result = await backendFetch<WorkspaceResponse>({
      method: "PATCH",
      path: `/workspaces/${workspaceId}`,
      apiKey: auth.session.apiKey,
      workspaceId: auth.session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      body: payload,
      timeoutMs: 10_000,
    });
    auth.session.workspace = result.data;
    return noStoreJson(result.data, 200, { "X-Request-ID": result.requestId });
  } catch (err) {
    return backendErrorToResponse(err, "Failed to update workspace.");
  }
}
