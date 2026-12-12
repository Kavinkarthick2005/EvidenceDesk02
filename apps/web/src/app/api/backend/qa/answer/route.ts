import { NextRequest, NextResponse } from "next/server";
import { getSessionFromRequest, validateSameOrigin } from "@/lib/auth/session";
import { BackendApiError, backendFetch } from "@/lib/api/backend-client";
import type { QARequest, QAResponse, RetrievalStrategy } from "@/types/api";

export const runtime = "nodejs";

const MAX_QA_JSON_BYTES = 32 * 1024;
const MAX_DOCUMENT_SCOPE_IDS = 50;
const UUID_REGEX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const ALLOWED_STRATEGIES = new Set<RetrievalStrategy>([
  "hybrid_rrf",
  "dense_only",
  "lexical_only",
]);

export async function POST(request: NextRequest): Promise<NextResponse> {
  if (!validateSameOrigin(request)) {
    return NextResponse.json(
      { error: "csrf_rejected", detail: "Cross-origin QA request rejected." },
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

  const contentLengthHeader = request.headers.get("content-length");
  if (contentLengthHeader !== null) {
    const parsedLength = Number(contentLengthHeader);
    if (!Number.isFinite(parsedLength) || parsedLength < 0) {
      return NextResponse.json(
        { error: "validation_error", detail: "Invalid Content-Length header." },
        { status: 400, headers: { "Cache-Control": "no-store" } }
      );
    }
    if (parsedLength > MAX_QA_JSON_BYTES) {
      return NextResponse.json(
        { error: "payload_too_large", detail: "QA request payload exceeds 32 KB limit." },
        { status: 413, headers: { "Cache-Control": "no-store" } }
      );
    }
  }

  // Read bounded request body before JSON parsing
  let rawText = "";
  try {
    const reader = request.body?.getReader();
    if (!reader) {
      return NextResponse.json(
        { error: "validation_error", detail: "Request body is required." },
        { status: 400, headers: { "Cache-Control": "no-store" } }
      );
    }
    const chunks: Uint8Array[] = [];
    let totalBytes = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value) {
        totalBytes += value.byteLength;
        if (totalBytes > MAX_QA_JSON_BYTES) {
          await reader.cancel();
          return NextResponse.json(
            { error: "payload_too_large", detail: "QA request payload exceeds 32 KB limit." },
            { status: 413, headers: { "Cache-Control": "no-store" } }
          );
        }
        chunks.push(value);
      }
    }
    const merged = new Uint8Array(totalBytes);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.byteLength;
    }
    rawText = new TextDecoder().decode(merged);
  } catch {
    return NextResponse.json(
      { error: "invalid_request", detail: "Unable to read QA request body." },
      { status: 400, headers: { "Cache-Control": "no-store" } }
    );
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return NextResponse.json(
      { error: "invalid_json", detail: "Request body must be valid JSON." },
      { status: 400, headers: { "Cache-Control": "no-store" } }
    );
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return NextResponse.json(
      { error: "validation_error", detail: "QA payload must be a JSON object." },
      { status: 422, headers: { "Cache-Control": "no-store" } }
    );
  }

  const record = parsed as Record<string, unknown>;
  const query = typeof record.query === "string" ? record.query.trim() : "";
  if (query.length < 1 || query.length > 2000) {
    return NextResponse.json(
      {
        error: "validation_error",
        detail: "Question must be between 1 and 2000 characters.",
      },
      { status: 422, headers: { "Cache-Control": "no-store" } }
    );
  }

  let strategy: RetrievalStrategy = "hybrid_rrf";
  if (record.strategy !== undefined && record.strategy !== null) {
    if (
      typeof record.strategy !== "string" ||
      !ALLOWED_STRATEGIES.has(record.strategy as RetrievalStrategy)
    ) {
      return NextResponse.json(
        {
          error: "validation_error",
          detail: "Strategy must be one of: hybrid_rrf, dense_only, lexical_only.",
        },
        { status: 422, headers: { "Cache-Control": "no-store" } }
      );
    }
    strategy = record.strategy as RetrievalStrategy;
  }

  let topK = 5;
  if (record.top_k !== undefined && record.top_k !== null) {
    if (
      typeof record.top_k !== "number" ||
      !Number.isInteger(record.top_k) ||
      record.top_k < 1 ||
      record.top_k > 50
    ) {
      return NextResponse.json(
        { error: "validation_error", detail: "top_k must be an integer between 1 and 50." },
        { status: 422, headers: { "Cache-Control": "no-store" } }
      );
    }
    topK = record.top_k;
  }

  let documentIds: string[] | null = null;
  if (record.document_ids !== undefined && record.document_ids !== null) {
    if (!Array.isArray(record.document_ids)) {
      return NextResponse.json(
        { error: "validation_error", detail: "document_ids must be an array of UUIDs." },
        { status: 422, headers: { "Cache-Control": "no-store" } }
      );
    }
    if (record.document_ids.length > MAX_DOCUMENT_SCOPE_IDS) {
      return NextResponse.json(
        {
          error: "validation_error",
          detail: `At most ${MAX_DOCUMENT_SCOPE_IDS} document IDs may be selected.`,
        },
        { status: 422, headers: { "Cache-Control": "no-store" } }
      );
    }
    const validIds: string[] = [];
    for (const item of record.document_ids) {
      if (typeof item !== "string" || !UUID_REGEX.test(item)) {
        return NextResponse.json(
          { error: "validation_error", detail: "All document_ids must be valid UUIDs." },
          { status: 422, headers: { "Cache-Control": "no-store" } }
        );
      }
      validIds.push(item);
    }
    documentIds = validIds.length > 0 ? validIds : null;
  }

  const qaPayload: QARequest = {
    query,
    strategy,
    top_k: topK,
    document_ids: documentIds,
  };

  try {
    const result = await backendFetch<QAResponse>({
      method: "POST",
      path: "/qa/answer",
      apiKey: session.apiKey,
      workspaceId: session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      body: qaPayload,
      timeoutMs: 95_000,
      signal: request.signal,
    });

    return NextResponse.json(result.data, {
      status: 200,
      headers: {
        "Cache-Control": "no-store",
        "X-Request-ID": result.requestId,
      },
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
      { error: "internal_error", detail: "Failed to execute grounded QA request." },
      { status: 500, headers: { "Cache-Control": "no-store" } }
    );
  }
}
