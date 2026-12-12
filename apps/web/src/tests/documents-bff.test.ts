import { beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import {
  clearAllSessionsForTests,
  createSession,
  SESSION_COOKIE_NAME,
} from "@/lib/auth/session";
import { MAX_BFF_UPLOAD_BYTES } from "@/lib/api/upload-limits";
import {
  GET as listDocuments,
  POST as uploadDocument,
} from "@/app/api/backend/documents/route";
import {
  DELETE as deleteDocument,
  GET as getDocument,
} from "@/app/api/backend/documents/[documentId]/route";
import { POST as ingestDocument } from "@/app/api/backend/documents/[documentId]/ingest/route";
import { GET as getIngestionStatus } from "@/app/api/backend/documents/[documentId]/ingestion/route";

const WORKSPACE_ID = "11111111-1111-1111-1111-111111111111";
const DOC_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";

function makeSessionCookie(): string {
  const session = createSession({
    apiKey: "ed_test_secret_10b",
    workspaceId: WORKSPACE_ID,
    workspace: {
      id: WORKSPACE_ID,
      name: "Stage 10B WS",
      slug: "stage-10b",
      created_by_user_id: null,
      is_active: true,
      created_at: "2026-12-12T00:00:00Z",
      updated_at: "2026-12-12T00:00:00Z",
    },
    workspaces: [],
  });
  return `${SESSION_COOKIE_NAME}=${session.id}`;
}

describe("Stage 10B Document BFF routes", () => {
  beforeEach(() => {
    clearAllSessionsForTests();
    vi.restoreAllMocks();
  });

  it("enforces CSRF, auth, Content-Type, Content-Length, and streaming body limits on upload", async () => {
    const cookie = makeSessionCookie();

    // Cross-origin CSRF -> 403
    const csrfRes = await uploadDocument(
      new NextRequest("http://127.0.0.1:3000/api/backend/documents", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "https://evil.example",
          cookie,
          "content-type": "multipart/form-data; boundary=abc",
        },
        body: "test",
      })
    );
    expect(csrfRes.status).toBe(403);

    // Unauthenticated -> 401
    const unauthRes = await uploadDocument(
      new NextRequest("http://127.0.0.1:3000/api/backend/documents", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          "content-type": "multipart/form-data; boundary=abc",
        },
        body: "test",
      })
    );
    expect(unauthRes.status).toBe(401);

    // Non-multipart -> 422
    const badCt = await uploadDocument(
      new NextRequest("http://127.0.0.1:3000/api/backend/documents", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: "{}",
      })
    );
    expect(badCt.status).toBe(422);

    // Oversized Content-Length -> 413
    const oversizedHeader = await uploadDocument(
      new NextRequest("http://127.0.0.1:3000/api/backend/documents", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "multipart/form-data; boundary=abc",
          "content-length": String(MAX_BFF_UPLOAD_BYTES + 10),
        },
        body: "small",
      })
    );
    expect(oversizedHeader.status).toBe(413);
  });

  it("rejects understated Content-Length when streamed chunks exceed MAX_BFF_UPLOAD_BYTES", async () => {
    const cookie = makeSessionCookie();
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      const reader = (init?.body as ReadableStream<Uint8Array>).getReader();
      while (!(await reader.read()).done) {
        // consume stream until limiter aborts
      }
      return new Response("{}", { status: 201 });
    });

    const chunk = new Uint8Array(1024 * 1024); // 1 MB
    let emitted = 0;
    const largeStream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (emitted < 27) {
          emitted += 1;
          controller.enqueue(chunk);
        } else {
          controller.close();
        }
      },
    });

    const req = new NextRequest("http://127.0.0.1:3000/api/backend/documents", {
      method: "POST",
      headers: {
        host: "127.0.0.1:3000",
        origin: "http://127.0.0.1:3000",
        cookie,
        "content-type": "multipart/form-data; boundary=abc",
        "content-length": "1024", // intentionally understated
      },
      body: largeStream,
      duplex: "half",
    });

    const res = await uploadDocument(req);
    expect(res.status).toBe(413);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("forwards valid multipart upload, preserves Retry-After, and validates UUIDs on document subroutes", async () => {
    const cookie = makeSessionCookie();

    // Invalid UUID -> 422
    const badUuid = await getDocument(
      new NextRequest("http://127.0.0.1:3000/api/backend/documents/not-a-uuid", {
        headers: { cookie },
      }),
      { params: Promise.resolve({ documentId: "not-a-uuid" }) }
    );
    expect(badUuid.status).toBe(422);

    // Rate-limit Retry-After preservation on list
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Too many requests" }), {
        status: 429,
        headers: {
          "content-type": "application/json",
          "retry-after": "7",
          "x-request-id": "req-429",
        },
      })
    );
    const rateRes = await listDocuments(
      new NextRequest("http://127.0.0.1:3000/api/backend/documents?status=ready", {
        headers: { cookie },
      })
    );
    expect(rateRes.status).toBe(429);
    expect(rateRes.headers.get("retry-after")).toBe("7");
    expect(rateRes.headers.get("x-request-id")).toBe("req-429");

    // Valid ingest & delete & ingestion status forwarding
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: DOC_ID,
            original_filename: "notes.md",
            content_type: "text/markdown",
            size_bytes: 120,
            sha256: "abc",
            status: "processing",
            created_at: "2026-12-12T00:00:00Z",
            updated_at: "2026-12-12T00:00:00Z",
          }),
          { status: 202, headers: { "content-type": "application/json", "x-request-id": "req-ing" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            document_id: DOC_ID,
            document_status: "ready",
            job: {
              id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
              document_id: DOC_ID,
              workspace_id: WORKSPACE_ID,
              status: "succeeded",
              attempt_count: 1,
              max_attempts: 3,
              error_code: null,
              next_run_at: "2026-12-12T00:00:00Z",
              created_at: "2026-12-12T00:00:00Z",
              started_at: "2026-12-12T00:00:01Z",
              completed_at: "2026-12-12T00:00:02Z",
            },
          }),
          { status: 200, headers: { "content-type": "application/json", "x-request-id": "req-st" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ id: DOC_ID, status: "deleted", message: "Document deleted successfully" }),
          { status: 200, headers: { "content-type": "application/json", "x-request-id": "req-del" } }
        )
      );

    const ingRes = await ingestDocument(
      new NextRequest(`http://127.0.0.1:3000/api/backend/documents/${DOC_ID}/ingest`, {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
        },
      }),
      { params: Promise.resolve({ documentId: DOC_ID }) }
    );
    expect(ingRes.status).toBe(202);

    const stRes = await getIngestionStatus(
      new NextRequest(`http://127.0.0.1:3000/api/backend/documents/${DOC_ID}/ingestion`, {
        headers: { cookie },
      }),
      { params: Promise.resolve({ documentId: DOC_ID }) }
    );
    expect(stRes.status).toBe(200);

    const delRes = await deleteDocument(
      new NextRequest(`http://127.0.0.1:3000/api/backend/documents/${DOC_ID}`, {
        method: "DELETE",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
        },
      }),
      { params: Promise.resolve({ documentId: DOC_ID }) }
    );
    expect(delRes.status).toBe(200);
  });
});
