import { NextRequest, NextResponse } from "next/server";
import { getSessionFromRequest, validateSameOrigin } from "@/lib/auth/session";
import { BackendApiError, backendFetch } from "@/lib/api/backend-client";
import type { DocumentDeleteResponse, DocumentResponse } from "@/types/api";

const UUID_REGEX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function errorResponse(err: BackendApiError): NextResponse {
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

export async function GET(
  request: NextRequest,
  context: { params: Promise<{ documentId: string }> }
): Promise<NextResponse> {
  const session = getSessionFromRequest(request);
  if (!session) {
    return NextResponse.json(
      { error: "unauthorized", detail: "No active workspace session." },
      { status: 401, headers: { "Cache-Control": "no-store" } }
    );
  }

  const { documentId } = await context.params;
  if (!UUID_REGEX.test(documentId)) {
    return NextResponse.json(
      { error: "validation_error", detail: "Invalid document UUID." },
      { status: 422, headers: { "Cache-Control": "no-store" } }
    );
  }

  try {
    const result = await backendFetch<DocumentResponse>({
      path: `/documents/${documentId}`,
      apiKey: session.apiKey,
      workspaceId: session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      timeoutMs: 10_000,
    });
    return NextResponse.json(result.data, {
      status: 200,
      headers: { "Cache-Control": "no-store", "X-Request-ID": result.requestId },
    });
  } catch (err) {
    if (err instanceof BackendApiError) {
      return errorResponse(err);
    }
    return NextResponse.json(
      { error: "internal_error", detail: "Failed to retrieve document metadata." },
      { status: 500, headers: { "Cache-Control": "no-store" } }
    );
  }
}

export async function DELETE(
  request: NextRequest,
  context: { params: Promise<{ documentId: string }> }
): Promise<NextResponse> {
  if (!validateSameOrigin(request)) {
    return NextResponse.json(
      { error: "csrf_rejected", detail: "Cross-origin delete request rejected." },
      { status: 403, headers: { "Cache-Control": "no-store" } }
    );
  }

  const session = getSessionFromRequest(request);
  if (!session) {
    return NextResponse.json(
      { error: "unauthorized", detail: "No active workspace session." },
      { status: 401, headers: { "Cache-Control": "no-store" } }
    );
  }

  const { documentId } = await context.params;
  if (!UUID_REGEX.test(documentId)) {
    return NextResponse.json(
      { error: "validation_error", detail: "Invalid document UUID." },
      { status: 422, headers: { "Cache-Control": "no-store" } }
    );
  }

  try {
    const result = await backendFetch<DocumentDeleteResponse>({
      method: "DELETE",
      path: `/documents/${documentId}`,
      apiKey: session.apiKey,
      workspaceId: session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      timeoutMs: 15_000,
    });
    return NextResponse.json(result.data, {
      status: 200,
      headers: { "Cache-Control": "no-store", "X-Request-ID": result.requestId },
    });
  } catch (err) {
    if (err instanceof BackendApiError) {
      return errorResponse(err);
    }
    return NextResponse.json(
      { error: "internal_error", detail: "Failed to delete document." },
      { status: 500, headers: { "Cache-Control": "no-store" } }
    );
  }
}
