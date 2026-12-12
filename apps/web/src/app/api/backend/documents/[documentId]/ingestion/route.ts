import { NextRequest, NextResponse } from "next/server";
import { getSessionFromRequest } from "@/lib/auth/session";
import { BackendApiError, backendFetch } from "@/lib/api/backend-client";
import type { DocumentIngestionStatusResponse } from "@/types/api";

const UUID_REGEX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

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
    const result = await backendFetch<DocumentIngestionStatusResponse>({
      path: `/documents/${documentId}/ingestion`,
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
      { error: "internal_error", detail: "Failed to fetch document ingestion status." },
      { status: 500, headers: { "Cache-Control": "no-store" } }
    );
  }
}
