import { beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import {
  clearAllSessionsForTests,
  createSession,
  getSessionById,
  SESSION_COOKIE_NAME,
} from "@/lib/auth/session";
import { PATCH as patchWorkspace } from "@/app/api/backend/workspaces/[workspaceId]/route";
import { POST as addMember } from "@/app/api/backend/workspaces/[workspaceId]/members/route";
import {
  GET as listApiKeys,
  POST as createApiKey,
} from "@/app/api/backend/workspaces/[workspaceId]/api-keys/route";
import { DELETE as revokeApiKey } from "@/app/api/backend/workspaces/[workspaceId]/api-keys/[keyId]/route";
import { POST as rotateApiKey } from "@/app/api/backend/workspaces/[workspaceId]/api-keys/[keyId]/rotate/route";
import { GET as listAuditLogs } from "@/app/api/backend/workspaces/[workspaceId]/audit-logs/route";

const WS_ID = "11111111-1111-1111-1111-111111111111";
const OTHER_WS_ID = "99999999-9999-9999-9999-999999999999";
const USER_ID = "22222222-2222-2222-2222-222222222222";
const KEY_ID = "33333333-3333-3333-3333-333333333333";

function makeSession() {
  return createSession({
    apiKey: "ed_test_aabbccdd_secretvalue1234567890",
    workspaceId: WS_ID,
    workspace: {
      id: WS_ID,
      name: "Admin WS",
      slug: "admin-ws",
      created_by_user_id: USER_ID,
      is_active: true,
      created_at: "2026-12-12T00:00:00Z",
      updated_at: "2026-12-12T00:00:00Z",
    },
    workspaces: [],
  });
}

describe("Stage 10D Administration BFF routes", () => {
  beforeEach(() => {
    clearAllSessionsForTests();
    vi.restoreAllMocks();
  });

  it("enforces auth, CSRF, workspace isolation, and disallowed scopes", async () => {
    const s = makeSession();
    const cookie = `${SESSION_COOKIE_NAME}=${s.id}`;

    // Cross-workspace path pivot -> 403
    const pivot = await listApiKeys(
      new NextRequest(`http://127.0.0.1:3000/api/backend/workspaces/${OTHER_WS_ID}/api-keys`, {
        headers: { cookie },
      }),
      { params: Promise.resolve({ workspaceId: OTHER_WS_ID }) }
    );
    expect(pivot.status).toBe(403);

    // Cross-origin CSRF -> 403
    const csrf = await patchWorkspace(
      new NextRequest(`http://127.0.0.1:3000/api/backend/workspaces/${WS_ID}`, {
        method: "PATCH",
        headers: {
          host: "127.0.0.1:3000",
          origin: "https://evil.example",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ name: "Hacked" }),
      }),
      { params: Promise.resolve({ workspaceId: WS_ID }) }
    );
    expect(csrf.status).toBe(403);

    // Disallowed global superuser scope -> 422
    const badScope = await createApiKey(
      new NextRequest(`http://127.0.0.1:3000/api/backend/workspaces/${WS_ID}/api-keys`, {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ name: "Escalation", scopes: ["system:admin"] }),
      }),
      { params: Promise.resolve({ workspaceId: WS_ID }) }
    );
    expect(badScope.status).toBe(422);

    // Invalid user UUID on addMember -> 422
    const badUser = await addMember(
      new NextRequest(`http://127.0.0.1:3000/api/backend/workspaces/${WS_ID}/members`, {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ user_id: "not-a-uuid", role: "member" }),
      }),
      { params: Promise.resolve({ workspaceId: WS_ID }) }
    );
    expect(badUser.status).toBe(422);
  });

  it("handles key creation, rotation, current-session key revocation, and audit logs with Cache-Control: no-store", async () => {
    const s = makeSession();
    const cookie = `${SESSION_COOKIE_NAME}=${s.id}`;

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: KEY_ID,
            key: "ed_test_11223344_newsecret",
            key_prefix: "ed_test_11223344",
            name: "New Key",
            user_id: USER_ID,
            workspace_id: WS_ID,
            scopes: ["documents:read"],
            expires_at: null,
            created_at: "2026-12-12T00:00:00Z",
          }),
          { status: 201, headers: { "content-type": "application/json", "x-request-id": "req-k1" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: KEY_ID,
            key: "ed_test_55667788_rotsecret",
            key_prefix: "ed_test_55667788",
            name: "Rotated Key",
            user_id: USER_ID,
            workspace_id: WS_ID,
            scopes: ["documents:read"],
            expires_at: null,
            created_at: "2026-12-12T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json", "x-request-id": "req-rot" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ items: [], total: 0, skip: 0, limit: 50 }),
          { status: 200, headers: { "content-type": "application/json", "x-request-id": "req-aud" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: KEY_ID,
            key_prefix: "ed_test_aabbccdd",
            name: "Current Session Key",
            user_id: USER_ID,
            workspace_id: WS_ID,
            scopes: ["documents:read"],
            is_active: false,
            expires_at: null,
            revoked_at: "2026-12-12T00:05:00Z",
            last_used_at: null,
            replaced_by_key_id: null,
            created_at: "2026-12-12T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json", "x-request-id": "req-rev" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ detail: "API key has been revoked." }),
          { status: 401, headers: { "content-type": "application/json" } }
        )
      );

    const createdRes = await createApiKey(
      new NextRequest(`http://127.0.0.1:3000/api/backend/workspaces/${WS_ID}/api-keys`, {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ name: "New Key", scopes: ["documents:read"] }),
      }),
      { params: Promise.resolve({ workspaceId: WS_ID }) }
    );
    expect(createdRes.status).toBe(201);
    expect(createdRes.headers.get("cache-control")).toBe("no-store");

    const rotatedRes = await rotateApiKey(
      new NextRequest(`http://127.0.0.1:3000/api/backend/workspaces/${WS_ID}/api-keys/${KEY_ID}/rotate`, {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ grace_period_seconds: 60 }),
      }),
      { params: Promise.resolve({ workspaceId: WS_ID, keyId: KEY_ID }) }
    );
    expect(rotatedRes.status).toBe(200);
    expect(rotatedRes.headers.get("cache-control")).toBe("no-store");

    const auditRes = await listAuditLogs(
      new NextRequest(`http://127.0.0.1:3000/api/backend/workspaces/${WS_ID}/audit-logs?outcome=success`, {
        headers: { cookie },
      }),
      { params: Promise.resolve({ workspaceId: WS_ID }) }
    );
    expect(auditRes.status).toBe(200);

    // Revoking current session key invalidates server session
    const revokeRes = await revokeApiKey(
      new NextRequest(`http://127.0.0.1:3000/api/backend/workspaces/${WS_ID}/api-keys/${KEY_ID}`, {
        method: "DELETE",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
        },
      }),
      { params: Promise.resolve({ workspaceId: WS_ID, keyId: KEY_ID }) }
    );
    expect(revokeRes.status).toBe(200);
    const revokeJson = (await revokeRes.json()) as { session_invalidated?: boolean };
    expect(revokeJson.session_invalidated).toBe(true);
    expect(getSessionById(s.id)).toBeNull();
  });
});
