import { beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import { clearAllSessionsForTests, SESSION_COOKIE_NAME } from "@/lib/auth/session";
import { GET as getSession, POST as postSession, DELETE as deleteSessionRoute } from "@/app/api/auth/session/route";
import { GET as getDocuments } from "@/app/api/backend/documents/route";

describe("BFF session and allowlisted backend routes", () => {
  beforeEach(() => {
    clearAllSessionsForTests();
    vi.restoreAllMocks();
  });

  it("rejects cross-origin POST /api/auth/session with 403", async () => {
    const req = new NextRequest("http://127.0.0.1:3000/api/auth/session", {
      method: "POST",
      headers: {
        host: "127.0.0.1:3000",
        origin: "https://attacker.example",
        "content-type": "application/json",
      },
      body: JSON.stringify({ api_key: "ed_fake_key_12345678" }),
    });
    const res = await postSession(req);
    expect(res.status).toBe(403);
  });

  it("connects via backend validation, sets HttpOnly cookie, never returns apiKey, and injects headers on /api/backend/documents", async () => {
    const fakeWorkspace = {
      id: "22222222-2222-2222-2222-222222222222",
      name: "Test Workspace",
      slug: "test-ws",
      created_by_user_id: null,
      is_active: true,
      created_at: "2026-12-12T00:00:00Z",
      updated_at: "2026-12-12T00:00:00Z",
    };

    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      const headers = new Headers(init?.headers);
      expect(headers.get("authorization")).toBe("Bearer ed_live_test_key_999999");

      if (url.includes("/workspaces")) {
        return new Response(
          JSON.stringify({ items: [fakeWorkspace], total: 1 }),
          {
            status: 200,
            headers: { "content-type": "application/json", "x-request-id": "req-ws-1" },
          }
        );
      }
      if (url.includes("/documents?limit=1")) {
        return new Response(
          JSON.stringify({ items: [], total: 0 }),
          {
            status: 200,
            headers: { "content-type": "application/json", "x-request-id": "req-doc-probe" },
          }
        );
      }
      if (url.includes("/documents?skip=0&limit=50")) {
        expect(headers.get("x-workspace-id")).toBe(fakeWorkspace.id);
        return new Response(
          JSON.stringify({ items: [], total: 0, skip: 0, limit: 50 }),
          {
            status: 200,
            headers: { "content-type": "application/json", "x-request-id": "req-doc-list" },
          }
        );
      }
      return new Response(null, { status: 404 });
    });

    const connectReq = new NextRequest("http://127.0.0.1:3000/api/auth/session", {
      method: "POST",
      headers: {
        host: "127.0.0.1:3000",
        origin: "http://127.0.0.1:3000",
        "content-type": "application/json",
      },
      body: JSON.stringify({ api_key: "ed_live_test_key_999999" }),
    });

    const connectRes = await postSession(connectReq);
    expect(connectRes.status).toBe(200);
    const connectJson = (await connectRes.json()) as Record<string, unknown>;
    expect(connectJson.authenticated).toBe(true);
    expect(JSON.stringify(connectJson)).not.toContain("ed_live_test_key_999999");

    const cookie = connectRes.cookies.get(SESSION_COOKIE_NAME);
    expect(cookie?.value).toBeTruthy();
    expect(cookie?.httpOnly).toBe(true);

    // Unauthenticated request returns 401
    const unauthDocsRes = await getDocuments(
      new NextRequest("http://127.0.0.1:3000/api/backend/documents")
    );
    expect(unauthDocsRes.status).toBe(401);

    // Authenticated request succeeds with injected headers
    const authDocsReq = new NextRequest("http://127.0.0.1:3000/api/backend/documents", {
      headers: {
        cookie: `${SESSION_COOKIE_NAME}=${cookie?.value}`,
      },
    });
    const authDocsRes = await getDocuments(authDocsReq);
    expect(authDocsRes.status).toBe(200);
    expect(authDocsRes.headers.get("x-request-id")).toBe("req-doc-list");

    // Logout clears session
    const logoutReq = new NextRequest("http://127.0.0.1:3000/api/auth/session", {
      method: "DELETE",
      headers: {
        host: "127.0.0.1:3000",
        origin: "http://127.0.0.1:3000",
        cookie: `${SESSION_COOKIE_NAME}=${cookie?.value}`,
      },
    });
    const logoutRes = await deleteSessionRoute(logoutReq);
    expect(logoutRes.status).toBe(200);

    const sessionCheck = await getSession(
      new NextRequest("http://127.0.0.1:3000/api/auth/session", {
        headers: { cookie: `${SESSION_COOKIE_NAME}=${cookie?.value}` },
      })
    );
    const sessionCheckJson = (await sessionCheck.json()) as { authenticated: boolean };
    expect(sessionCheckJson.authenticated).toBe(false);
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });
});
