import { NextRequest, NextResponse } from "next/server";
import {
  attachSessionCookie,
  clearSessionCookie,
  createSession,
  deleteSession,
  getSessionFromRequest,
  SESSION_COOKIE_NAME,
  validateSameOrigin,
} from "@/lib/auth/session";
import { BackendApiError, validateWorkspaceCredentials } from "@/lib/api/backend-client";
import type { SessionInfoResponse } from "@/types/api";

const UUID_REGEX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export async function GET(request: NextRequest): Promise<NextResponse> {
  const session = getSessionFromRequest(request);
  if (!session) {
    const body: SessionInfoResponse = {
      authenticated: false,
      workspace: null,
      workspaces: [],
      expires_at: null,
    };
    return NextResponse.json(body, {
      status: 200,
      headers: { "Cache-Control": "no-store" },
    });
  }

  const body: SessionInfoResponse = {
    authenticated: true,
    workspace: session.workspace,
    workspaces: session.workspaces,
    expires_at: new Date(session.expiresAt).toISOString(),
    key_prefix: session.keyPrefix,
  };
  return NextResponse.json(body, {
    status: 200,
    headers: { "Cache-Control": "no-store" },
  });
}

export async function POST(request: NextRequest): Promise<NextResponse> {
  if (!validateSameOrigin(request)) {
    return NextResponse.json(
      { error: "csrf_rejected", detail: "Cross-origin session request rejected." },
      { status: 403, headers: { "Cache-Control": "no-store" } }
    );
  }

  let payload: unknown;
  try {
    payload = await request.json();
  } catch {
    return NextResponse.json(
      { error: "invalid_json", detail: "Request body must be valid JSON." },
      { status: 400, headers: { "Cache-Control": "no-store" } }
    );
  }

  const record = (payload && typeof payload === "object" ? payload : {}) as Record<
    string,
    unknown
  >;
  const apiKey = typeof record.api_key === "string" ? record.api_key.trim() : "";
  const rawWorkspaceId =
    typeof record.workspace_id === "string" ? record.workspace_id.trim() : "";
  const workspaceId = rawWorkspaceId.length > 0 ? rawWorkspaceId : null;

  if (!apiKey || apiKey.length < 8 || apiKey.length > 512) {
    return NextResponse.json(
      { error: "validation_error", detail: "A valid workspace API key is required." },
      { status: 422, headers: { "Cache-Control": "no-store" } }
    );
  }
  if (workspaceId && !UUID_REGEX.test(workspaceId)) {
    return NextResponse.json(
      { error: "validation_error", detail: "Workspace ID must be a valid UUID." },
      { status: 422, headers: { "Cache-Control": "no-store" } }
    );
  }

  const requestId = request.headers.get("x-request-id");
  try {
    const validated = await validateWorkspaceCredentials({
      apiKey,
      workspaceId,
      requestId,
    });

    // Replace any existing session cookie cleanly.
    const existingId = request.cookies.get(SESSION_COOKIE_NAME)?.value;
    if (existingId) {
      deleteSession(existingId);
    }

    const session = createSession({
      apiKey,
      workspaceId: validated.workspace.id,
      workspace: validated.workspace,
      workspaces: validated.workspaces,
    });

    const body: SessionInfoResponse = {
      authenticated: true,
      workspace: session.workspace,
      workspaces: session.workspaces,
      expires_at: new Date(session.expiresAt).toISOString(),
      key_prefix: session.keyPrefix,
      request_id: validated.requestId,
    };

    const response = NextResponse.json(body, {
      status: 200,
      headers: {
        "Cache-Control": "no-store",
        "X-Request-ID": validated.requestId,
      },
    });
    attachSessionCookie(response, session, request);
    return response;
  } catch (err) {
    if (err instanceof BackendApiError) {
      const headers: Record<string, string> = { "Cache-Control": "no-store" };
      if (err.requestId) {
        headers["X-Request-ID"] = err.requestId;
      }
      if (err.retryAfter) {
        headers["Retry-After"] = err.retryAfter;
      }
      return NextResponse.json(
        { error: err.code, detail: err.message, request_id: err.requestId },
        { status: err.status, headers }
      );
    }
    return NextResponse.json(
      { error: "internal_error", detail: "Failed to validate workspace credentials." },
      { status: 500, headers: { "Cache-Control": "no-store" } }
    );
  }
}

export async function DELETE(request: NextRequest): Promise<NextResponse> {
  if (!validateSameOrigin(request)) {
    return NextResponse.json(
      { error: "csrf_rejected", detail: "Cross-origin logout request rejected." },
      { status: 403, headers: { "Cache-Control": "no-store" } }
    );
  }

  const sessionId = request.cookies.get(SESSION_COOKIE_NAME)?.value;
  deleteSession(sessionId);

  const response = NextResponse.json(
    { authenticated: false },
    { status: 200, headers: { "Cache-Control": "no-store" } }
  );
  clearSessionCookie(response, request);
  return response;
}
