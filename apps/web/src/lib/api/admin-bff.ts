import "server-only";
import { NextRequest, NextResponse } from "next/server";
import { getSessionFromRequest, type ServerSession, validateSameOrigin } from "@/lib/auth/session";
import { BackendApiError } from "@/lib/api/backend-client";

if (typeof window !== "undefined" && !process.env.VITEST) {
  throw new Error("apps/web/src/lib/api/admin-bff.ts is server-only.");
}

export const UUID_REGEX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MAX_ADMIN_JSON_BYTES = 16 * 1024;

export function noStoreJson(
  body: unknown,
  status = 200,
  extraHeaders?: Record<string, string>
): NextResponse {
  return NextResponse.json(body, {
    status,
    headers: {
      "Cache-Control": "no-store",
      Pragma: "no-cache",
      ...extraHeaders,
    },
  });
}

export function backendErrorToResponse(err: unknown, fallbackMessage: string): NextResponse {
  if (err instanceof BackendApiError) {
    const headers: Record<string, string> = {};
    if (err.requestId) {
      headers["X-Request-ID"] = err.requestId;
    }
    if (err.retryAfter) {
      headers["Retry-After"] = err.retryAfter;
    }
    return noStoreJson(
      { error: err.code, detail: err.message, request_id: err.requestId },
      err.status,
      headers
    );
  }
  return noStoreJson({ error: "internal_error", detail: fallbackMessage }, 500);
}

export function requireWorkspaceSession(
  request: NextRequest,
  workspaceId: string,
  options?: { mutation?: boolean }
): { session: ServerSession } | { error: NextResponse } {
  if (options?.mutation && !validateSameOrigin(request)) {
    return {
      error: noStoreJson(
        { error: "csrf_rejected", detail: "Cross-origin administration request rejected." },
        403
      ),
    };
  }

  const session = getSessionFromRequest(request);
  if (!session) {
    return {
      error: noStoreJson(
        { error: "unauthorized", detail: "No active workspace session." },
        401
      ),
    };
  }

  if (!UUID_REGEX.test(workspaceId)) {
    return {
      error: noStoreJson({ error: "validation_error", detail: "Invalid workspace UUID." }, 422),
    };
  }

  // Never allow browser-supplied path workspaceId to pivot outside the active session workspace.
  if (session.workspaceId && session.workspaceId !== workspaceId) {
    return {
      error: noStoreJson(
        {
          error: "forbidden",
          detail: "Requested workspace does not match the active session workspace.",
        },
        403
      ),
    };
  }

  return { session };
}

export async function readBoundedJsonObject(
  request: NextRequest
): Promise<{ data: Record<string, unknown> } | { error: NextResponse }> {
  const cl = request.headers.get("content-length");
  if (cl !== null) {
    const parsedLength = Number(cl);
    if (!Number.isFinite(parsedLength) || parsedLength < 0) {
      return {
        error: noStoreJson({ error: "validation_error", detail: "Invalid Content-Length." }, 400),
      };
    }
    if (parsedLength > MAX_ADMIN_JSON_BYTES) {
      return {
        error: noStoreJson(
          { error: "payload_too_large", detail: "Request payload exceeds 16 KB limit." },
          413
        ),
      };
    }
  }

  let rawText = "";
  try {
    const reader = request.body?.getReader();
    if (!reader) {
      return {
        error: noStoreJson({ error: "validation_error", detail: "Request body is required." }, 400),
      };
    }
    const chunks: Uint8Array[] = [];
    let total = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value) {
        total += value.byteLength;
        if (total > MAX_ADMIN_JSON_BYTES) {
          await reader.cancel();
          return {
            error: noStoreJson(
              { error: "payload_too_large", detail: "Request payload exceeds 16 KB limit." },
              413
            ),
          };
        }
        chunks.push(value);
      }
    }
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.byteLength;
    }
    rawText = new TextDecoder().decode(merged);
  } catch {
    return {
      error: noStoreJson({ error: "invalid_request", detail: "Unable to read request body." }, 400),
    };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return {
      error: noStoreJson({ error: "invalid_json", detail: "Request body must be valid JSON." }, 400),
    };
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return {
      error: noStoreJson({ error: "validation_error", detail: "Payload must be a JSON object." }, 422),
    };
  }

  return { data: parsed as Record<string, unknown> };
}
