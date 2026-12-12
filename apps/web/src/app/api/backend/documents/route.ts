import crypto from "node:crypto";
import { NextRequest, NextResponse } from "next/server";
import { getApiBaseUrl } from "@/lib/config/env";
import { getSessionFromRequest, validateSameOrigin } from "@/lib/auth/session";
import {
  BackendApiError,
  backendFetch,
  sanitizeErrorMessage,
} from "@/lib/api/backend-client";
import { MAX_BFF_UPLOAD_BYTES } from "@/lib/api/upload-limits";
import type { ApiErrorPayload, DocumentListResponse, DocumentStatus } from "@/types/api";

export const runtime = "nodejs";

const MAX_CONCURRENT_UPLOADS = 4;
const ALLOWED_STATUSES = new Set<DocumentStatus>(["uploaded", "processing", "ready", "failed"]);

let activeUploads = 0;

class UploadBodyTooLargeError extends Error {
  constructor() {
    super("Upload body exceeds maximum allowed size.");
    this.name = "UploadBodyTooLargeError";
  }
}

export async function GET(request: NextRequest): Promise<NextResponse> {
  const session = getSessionFromRequest(request);
  if (!session) {
    return NextResponse.json(
      { error: "unauthorized", detail: "No active workspace session." },
      { status: 401, headers: { "Cache-Control": "no-store" } }
    );
  }

  const skipRaw = request.nextUrl.searchParams.get("skip") ?? "0";
  const limitRaw = request.nextUrl.searchParams.get("limit") ?? "50";
  const statusParam = request.nextUrl.searchParams.get("status")?.trim() ?? "";

  const skip = Math.max(0, Number.parseInt(skipRaw, 10) || 0);
  const limit = Math.min(100, Math.max(1, Number.parseInt(limitRaw, 10) || 50));

  if (statusParam && !ALLOWED_STATUSES.has(statusParam as DocumentStatus)) {
    return NextResponse.json(
      { error: "validation_error", detail: "Invalid document status filter." },
      { status: 422, headers: { "Cache-Control": "no-store" } }
    );
  }

  const query = new URLSearchParams({
    skip: String(skip),
    limit: String(limit),
  });
  if (statusParam) {
    query.set("status", statusParam);
  }

  try {
    const result = await backendFetch<DocumentListResponse>({
      path: `/documents?${query.toString()}`,
      apiKey: session.apiKey,
      workspaceId: session.workspaceId,
      requestId: request.headers.get("x-request-id"),
      timeoutMs: 15_000,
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
      { error: "internal_error", detail: "Failed to fetch workspace documents." },
      { status: 500, headers: { "Cache-Control": "no-store" } }
    );
  }
}

export async function POST(request: NextRequest): Promise<NextResponse> {
  if (!validateSameOrigin(request)) {
    return NextResponse.json(
      { error: "csrf_rejected", detail: "Cross-origin upload request rejected." },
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

  const contentType = request.headers.get("content-type") || "";
  if (!contentType.toLowerCase().startsWith("multipart/form-data")) {
    return NextResponse.json(
      { error: "validation_error", detail: "Content-Type must be multipart/form-data." },
      { status: 422, headers: { "Cache-Control": "no-store" } }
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
    if (parsedLength > MAX_BFF_UPLOAD_BYTES) {
      return NextResponse.json(
        {
          error: "payload_too_large",
          detail: "Document upload exceeds maximum allowed size of 25 MB.",
        },
        { status: 413, headers: { "Cache-Control": "no-store" } }
      );
    }
  }

  if (!request.body) {
    return NextResponse.json(
      { error: "validation_error", detail: "Upload request body is required." },
      { status: 422, headers: { "Cache-Control": "no-store" } }
    );
  }

  if (activeUploads >= MAX_CONCURRENT_UPLOADS) {
    return NextResponse.json(
      {
        error: "service_unavailable",
        detail: "Too many concurrent uploads in progress. Please retry shortly.",
      },
      { status: 503, headers: { "Cache-Control": "no-store", "Retry-After": "2" } }
    );
  }

  const autoIngestParam = request.nextUrl.searchParams.get("auto_ingest");
  const autoIngest = autoIngestParam === null ? "true" : autoIngestParam === "false" ? "false" : "true";

  const requestId = request.headers.get("x-request-id")?.trim() || crypto.randomUUID();
  activeUploads += 1;

  let bodyTooLarge = false;
  try {
    let receivedBytes = 0;
    const limiterStream = new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        receivedBytes += chunk.byteLength;
        if (receivedBytes > MAX_BFF_UPLOAD_BYTES) {
          bodyTooLarge = true;
          controller.error(new UploadBodyTooLargeError());
          return;
        }
        controller.enqueue(chunk);
      },
    });

    const boundedBody = request.body.pipeThrough(limiterStream);
    const timeoutSignal = AbortSignal.timeout(95_000);
    const combinedSignal = request.signal
      ? AbortSignal.any([request.signal, timeoutSignal])
      : timeoutSignal;

    const headers = new Headers();
    headers.set("Authorization", `Bearer ${session.apiKey}`);
    if (session.workspaceId) {
      headers.set("X-Workspace-Id", session.workspaceId);
    }
    headers.set("X-Request-ID", requestId);
    headers.set("Content-Type", contentType);
    headers.set("Accept", "application/json");

    const backendRes = await fetch(
      `${getApiBaseUrl()}/documents?auto_ingest=${autoIngest}`,
      {
        method: "POST",
        headers,
        body: boundedBody,
        // @ts-expect-error Node.js fetch requires duplex: "half" for ReadableStream request bodies.
        duplex: "half",
        cache: "no-store",
        signal: combinedSignal,
      }
    );

    const responseRequestId = backendRes.headers.get("x-request-id") || requestId;
    const retryAfter = backendRes.headers.get("retry-after");

    let parsed: unknown = null;
    try {
      parsed = await backendRes.json();
    } catch {
      parsed = null;
    }

    const responseHeaders: Record<string, string> = {
      "Cache-Control": "no-store",
      "X-Request-ID": responseRequestId,
    };
    if (retryAfter) {
      responseHeaders["Retry-After"] = retryAfter;
    }

    if (!backendRes.ok) {
      const sanitized = sanitizeErrorMessage(
        backendRes.status,
        (parsed as ApiErrorPayload | null) ?? null
      );
      return NextResponse.json(
        { error: sanitized.code, detail: sanitized.message, request_id: responseRequestId },
        { status: backendRes.status, headers: responseHeaders }
      );
    }

    return NextResponse.json(parsed, {
      status: backendRes.status,
      headers: responseHeaders,
    });
  } catch (err) {
    if (
      bodyTooLarge ||
      err instanceof UploadBodyTooLargeError ||
      (err instanceof Error && err.cause instanceof UploadBodyTooLargeError)
    ) {
      return NextResponse.json(
        {
          error: "payload_too_large",
          detail: "Document upload exceeds maximum allowed size of 25 MB.",
          request_id: requestId,
        },
        { status: 413, headers: { "Cache-Control": "no-store", "X-Request-ID": requestId } }
      );
    }
    const isTimeout = err instanceof Error && err.name === "TimeoutError";
    return NextResponse.json(
      {
        error: isTimeout ? "gateway_timeout" : "service_unavailable",
        detail: isTimeout
          ? "Upload timed out before completion. Refresh the document list before retrying."
          : "Cannot reach the EvidenceDesk backend service.",
        request_id: requestId,
      },
      {
        status: isTimeout ? 504 : 503,
        headers: { "Cache-Control": "no-store", "X-Request-ID": requestId },
      }
    );
  } finally {
    activeUploads = Math.max(0, activeUploads - 1);
  }
}
