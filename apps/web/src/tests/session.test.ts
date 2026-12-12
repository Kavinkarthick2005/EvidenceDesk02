import { beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import {
  clearAllSessionsForTests,
  createSession,
  deleteSession,
  getSessionById,
  validateSameOrigin,
} from "@/lib/auth/session";
import type { WorkspaceResponse } from "@/types/api";

const sampleWorkspace: WorkspaceResponse = {
  id: "11111111-1111-1111-1111-111111111111",
  name: "Alpha Workspace",
  slug: "alpha-ws",
  created_by_user_id: null,
  is_active: true,
  created_at: "2026-12-12T00:00:00Z",
  updated_at: "2026-12-12T00:00:00Z",
};

describe("server-side session store and CSRF validation", () => {
  beforeEach(() => {
    clearAllSessionsForTests();
    vi.useRealTimers();
  });

  it("creates opaque sessions, enforces expiry, and clears on delete", () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-12T10:00:00Z"));

    const session = createSession({
      apiKey: "ed_test_secret_key_123456",
      workspaceId: sampleWorkspace.id,
      workspace: sampleWorkspace,
      workspaces: [sampleWorkspace],
    });

    expect(session.id.length).toBeGreaterThanOrEqual(32);
    expect(getSessionById(session.id)?.workspaceId).toBe(sampleWorkspace.id);

    vi.advanceTimersByTime(3601 * 1000);
    expect(getSessionById(session.id)).toBeNull();

    const s2 = createSession({
      apiKey: "ed_test_secret_key_abcdef",
      workspaceId: sampleWorkspace.id,
      workspace: sampleWorkspace,
      workspaces: [sampleWorkspace],
    });
    deleteSession(s2.id);
    expect(getSessionById(s2.id)).toBeNull();
  });

  it("validates same-origin headers and rejects cross-site requests", () => {
    const sameOriginReq = new NextRequest("http://127.0.0.1:3000/api/auth/session", {
      method: "POST",
      headers: {
        host: "127.0.0.1:3000",
        origin: "http://127.0.0.1:3000",
        "sec-fetch-site": "same-origin",
      },
    });
    expect(validateSameOrigin(sameOriginReq)).toBe(true);

    const evilOriginReq = new NextRequest("http://127.0.0.1:3000/api/auth/session", {
      method: "POST",
      headers: {
        host: "127.0.0.1:3000",
        origin: "https://evil.example",
      },
    });
    expect(validateSameOrigin(evilOriginReq)).toBe(false);

    const crossSiteFetchReq = new NextRequest("http://127.0.0.1:3000/api/auth/session", {
      method: "DELETE",
      headers: {
        host: "127.0.0.1:3000",
        "sec-fetch-site": "cross-site",
      },
    });
    expect(validateSameOrigin(crossSiteFetchReq)).toBe(false);
  });
});
