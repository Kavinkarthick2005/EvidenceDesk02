import { beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import {
  clearAllSessionsForTests,
  createSession,
  SESSION_COOKIE_NAME,
} from "@/lib/auth/session";
import { POST as askQuestion } from "@/app/api/backend/qa/answer/route";

const WORKSPACE_ID = "11111111-1111-1111-1111-111111111111";
const DOC_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";

function makeCookie(): string {
  const s = createSession({
    apiKey: "ed_test_qa_secret_key",
    workspaceId: WORKSPACE_ID,
    workspace: {
      id: WORKSPACE_ID,
      name: "QA WS",
      slug: "qa-ws",
      created_by_user_id: null,
      is_active: true,
      created_at: "2026-12-12T00:00:00Z",
      updated_at: "2026-12-12T00:00:00Z",
    },
    workspaces: [],
  });
  return `${SESSION_COOKIE_NAME}=${s.id}`;
}

describe("Stage 10C QA BFF route", () => {
  beforeEach(() => {
    clearAllSessionsForTests();
    vi.restoreAllMocks();
  });

  it("enforces CSRF, auth, bounded payload, and schema validation", async () => {
    const cookie = makeCookie();

    // Cross-origin CSRF -> 403
    const csrf = await askQuestion(
      new NextRequest("http://127.0.0.1:3000/api/backend/qa/answer", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "https://evil.example",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ query: "What is Helios-7?" }),
      })
    );
    expect(csrf.status).toBe(403);

    // Unauthenticated -> 401
    const unauth = await askQuestion(
      new NextRequest("http://127.0.0.1:3000/api/backend/qa/answer", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          "content-type": "application/json",
        },
        body: JSON.stringify({ query: "What is Helios-7?" }),
      })
    );
    expect(unauth.status).toBe(401);

    // Oversized JSON body (>32 KB) -> 413
    const huge = await askQuestion(
      new NextRequest("http://127.0.0.1:3000/api/backend/qa/answer", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ query: "x".repeat(40_000) }),
      })
    );
    expect(huge.status).toBe(413);

    // Invalid strategy -> 422
    const badStrategy = await askQuestion(
      new NextRequest("http://127.0.0.1:3000/api/backend/qa/answer", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ query: "Hello?", strategy: "unsupported_mode" }),
      })
    );
    expect(badStrategy.status).toBe(422);

    // Invalid document_ids UUID -> 422
    const badDocId = await askQuestion(
      new NextRequest("http://127.0.0.1:3000/api/backend/qa/answer", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ query: "Hello?", document_ids: ["bad-uuid"] }),
      })
    );
    expect(badDocId.status).toBe(422);
  });

  it("forwards valid QA request and preserves X-Request-ID and Retry-After", async () => {
    const cookie = makeCookie();

    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          query: "What is Helios-7 altitude?",
          answer: "Helios-7 operates at 540 km [1].",
          is_abstained: false,
          abstention_reason: null,
          abstention_tier: null,
          has_citations: true,
          is_valid_citations: true,
          citations: [
            {
              marker: "[1]",
              marker_id: 1,
              chunk_id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
              document_id: DOC_ID,
              document_filename: "helios.md",
              chunk_index: 0,
              text: "Helios-7 operates at 540 km.",
              score: 0.91,
              page_number: 1,
              page_numbers: [1],
              heading: "Orbit",
            },
          ],
        }),
        {
          status: 200,
          headers: { "content-type": "application/json", "x-request-id": "req-qa-200" },
        }
      )
    );

    const res = await askQuestion(
      new NextRequest("http://127.0.0.1:3000/api/backend/qa/answer", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({
          query: "What is Helios-7 altitude?",
          strategy: "hybrid_rrf",
          document_ids: [DOC_ID],
        }),
      })
    );

    expect(res.status).toBe(200);
    expect(res.headers.get("x-request-id")).toBe("req-qa-200");
    expect(res.headers.get("cache-control")).toBe("no-store");
    const callHeaders = new Headers(fetchMock.mock.calls[0]?.[1]?.headers);
    expect(callHeaders.get("authorization")).toBe("Bearer ed_test_qa_secret_key");
    expect(callHeaders.get("x-workspace-id")).toBe(WORKSPACE_ID);

    // Rate limit 429 preserves Retry-After
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Rate limit exceeded" }), {
        status: 429,
        headers: {
          "content-type": "application/json",
          "retry-after": "12",
          "x-request-id": "req-qa-429",
        },
      })
    );
    const rateRes = await askQuestion(
      new NextRequest("http://127.0.0.1:3000/api/backend/qa/answer", {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ query: "Rate limit test" }),
      })
    );
    expect(rateRes.status).toBe(429);
    expect(rateRes.headers.get("retry-after")).toBe("12");
  });
});
