import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextRequest } from "next/server";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearAllSessionsForTests,
  createSession,
  getSessionById,
  SESSION_COOKIE_NAME,
} from "@/lib/auth/session";
import { DELETE as revokeApiKey } from "@/app/api/backend/workspaces/[workspaceId]/api-keys/[keyId]/route";
import { POST as rotateApiKey } from "@/app/api/backend/workspaces/[workspaceId]/api-keys/[keyId]/rotate/route";
import { ToastProvider } from "@/components/ui/toast";
import { InspectorProvider } from "@/components/layout/InspectorContext";
import { ApiKeysTab } from "@/features/settings/ApiKeysTab";
import { AskWorkspace } from "@/features/qa/AskWorkspace";

const pushMock = vi.fn();
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: pushMock }),
}));
vi.mock("next/link", () => ({
  default: ({ href, children }: { href: string; children: React.ReactNode }) => (
    <a href={href}>{children}</a>
  ),
}));

const WS_ID = "11111111-1111-1111-1111-111111111111";
const KEY_ID = "33333333-3333-3333-3333-333333333333";

function makeSession(rawKey = "ed_test_aabbccdd_secret12345678") {
  return createSession({
    apiKey: rawKey,
    workspaceId: WS_ID,
    workspace: {
      id: WS_ID,
      name: "11A WS",
      slug: "11a-ws",
      created_by_user_id: null,
      is_active: true,
      created_at: "2026-12-12T00:00:00Z",
      updated_at: "2026-12-12T00:00:00Z",
    },
    workspaces: [],
  });
}

describe("Stage 11A credential & QA regression tests", () => {
  beforeEach(() => {
    clearAllSessionsForTests();
    vi.restoreAllMocks();
    pushMock.mockReset();
  });

  it("supports zero-second grace rotation of current session key without silently replacing session", async () => {
    const s = makeSession();
    const cookie = `${SESSION_COOKIE_NAME}=${s.id}`;

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          id: KEY_ID,
          key: "ed_test_99887766_successor_secret",
          key_prefix: "ed_test_99887766",
          name: "Current Session Key",
          user_id: "u1",
          workspace_id: WS_ID,
          scopes: ["api_keys:write"],
          expires_at: null,
          created_at: "2026-12-12T00:00:00Z",
        }),
        { status: 200, headers: { "content-type": "application/json", "x-request-id": "req-rot-0" } }
      )
    );

    const res = await rotateApiKey(
      new NextRequest(`http://127.0.0.1:3000/api/backend/workspaces/${WS_ID}/api-keys/${KEY_ID}/rotate`, {
        method: "POST",
        headers: {
          host: "127.0.0.1:3000",
          origin: "http://127.0.0.1:3000",
          cookie,
          "content-type": "application/json",
        },
        body: JSON.stringify({ grace_period_seconds: 0 }),
      }),
      { params: Promise.resolve({ workspaceId: WS_ID, keyId: KEY_ID }) }
    );

    expect(res.status).toBe(200);
    const json = (await res.json()) as { key: string };
    expect(json.key).toBe("ed_test_99887766_successor_secret");
    // Session credential must NOT be silently replaced
    expect(getSessionById(s.id)?.apiKey).toBe("ed_test_aabbccdd_secret12345678");
  });

  it("does not invalidate session on prefix collision if backend confirms session key is still 200", async () => {
    const s = makeSession();
    const cookie = `${SESSION_COOKIE_NAME}=${s.id}`;

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: KEY_ID,
            key_prefix: "ed_test_aabbccdd",
            name: "Colliding Prefix Key",
            user_id: "u2",
            workspace_id: WS_ID,
            scopes: ["documents:read"],
            is_active: false,
            expires_at: null,
            revoked_at: "2026-12-12T00:00:00Z",
            last_used_at: null,
            replaced_by_key_id: null,
            created_at: "2026-12-12T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json", "x-request-id": "req-del-col" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            id: WS_ID,
            name: "11A WS",
            slug: "11a-ws",
            created_by_user_id: null,
            is_active: true,
            created_at: "2026-12-12T00:00:00Z",
            updated_at: "2026-12-12T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        )
      );

    const res = await revokeApiKey(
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

    expect(res.status).toBe(200);
    const json = (await res.json()) as { session_invalidated: boolean };
    expect(json.session_invalidated).toBe(false);
    expect(getSessionById(s.id)).not.toBeNull();
  });

  it("clears OneTimeSecretDialog when workspaceId changes", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/api-keys") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            id: KEY_ID,
            key: "ed_test_12345678_ephemeral_secret",
            key_prefix: "ed_test_12345678",
            name: "Ephemeral",
            user_id: "u1",
            workspace_id: WS_ID,
            scopes: ["documents:read"],
            expires_at: null,
            created_at: "2026-12-12T00:00:00Z",
          }),
          { status: 201, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify({ items: [], total: 0 }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { rerender } = render(
      <QueryClientProvider client={qc}>
        <ToastProvider>
          <ApiKeysTab workspaceId={WS_ID} sessionKeyPrefix="ed_test_aabbccdd" />
        </ToastProvider>
      </QueryClientProvider>
    );

    fireEvent.click(screen.getByRole("button", { name: /Issue API Key/i }));
    fireEvent.change(screen.getByLabelText("Key Name"), { target: { value: "Ephemeral" } });
    fireEvent.click(screen.getByRole("button", { name: "Issue Key" }));

    await waitFor(() => {
      expect(screen.getByTestId("one-time-secret-value")).toBeInTheDocument();
    });

    // Switch workspace -> one-time secret must clear immediately
    rerender(
      <QueryClientProvider client={qc}>
        <ToastProvider>
          <ApiKeysTab
            workspaceId="99999999-9999-9999-9999-999999999999"
            sessionKeyPrefix="ed_test_aabbccdd"
          />
        </ToastProvider>
      </QueryClientProvider>
    );

    expect(screen.queryByTestId("one-time-secret-value")).not.toBeInTheDocument();
  });

  it("preserves selected document IDs across Next 50 / Prev 50 pagination in AskWorkspace", async () => {
    const docPage1 = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";
    const docPage2 = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb";

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/auth/session")) {
        return new Response(
          JSON.stringify({
            authenticated: true,
            workspace: {
              id: WS_ID,
              name: "Large WS",
              slug: "large-ws",
              created_by_user_id: null,
              is_active: true,
              created_at: "2026-12-12T00:00:00Z",
              updated_at: "2026-12-12T00:00:00Z",
            },
            workspaces: [],
            expires_at: "2026-12-13T00:00:00Z",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url.includes("skip=50")) {
        return new Response(
          JSON.stringify({
            items: [
              {
                id: docPage2,
                original_filename: "page2_doc.md",
                content_type: "text/markdown",
                size_bytes: 100,
                sha256: "b",
                status: "ready",
                created_at: "2026-12-12T00:00:00Z",
                updated_at: "2026-12-12T00:00:00Z",
              },
            ],
            total: 55,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({
          items: [
            {
              id: docPage1,
              original_filename: "page1_doc.md",
              content_type: "text/markdown",
              size_bytes: 100,
              sha256: "a",
              status: "ready",
              created_at: "2026-12-12T00:00:00Z",
              updated_at: "2026-12-12T00:00:00Z",
            },
          ],
          total: 55,
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <InspectorProvider>
          <ToastProvider>
            <AskWorkspace />
          </ToastProvider>
        </InspectorProvider>
      </QueryClientProvider>
    );

    await waitFor(() => {
      expect(screen.getByText("page1_doc.md")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByLabelText("page1_doc.md"));
    expect(screen.getByText(/1 selected/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Next 50" }));
    await waitFor(() => {
      expect(screen.getByText("page2_doc.md")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByLabelText("page2_doc.md"));
    expect(screen.getByText(/2 selected/i)).toBeInTheDocument();
  });
});
