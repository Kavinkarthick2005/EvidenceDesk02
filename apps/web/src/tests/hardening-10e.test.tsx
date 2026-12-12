import fs from "node:fs";
import path from "node:path";
import React from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Providers } from "@/components/providers";
import { AppShell } from "@/components/layout/AppShell";
import { AskWorkspace } from "@/features/qa/AskWorkspace";

vi.mock("next/link", () => ({
  default: ({ href, children }: { href: string; children: React.ReactNode }) => (
    <a href={href}>{children}</a>
  ),
}));

vi.mock("next/navigation", () => ({
  usePathname: () => "/ask",
  useRouter: () => ({ push: vi.fn() }),
}));

function walkFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkFiles(full));
    } else if (/\.(ts|tsx)$/.test(entry.name)) {
      out.push(full);
    }
  }
  return out;
}

describe("Stage 10E security & usability hardening", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("forbids client components and features from importing credential-bearing server modules", () => {
    const srcRoot = path.resolve(__dirname, "..");
    const restricted = [
      "@/lib/auth/session",
      "@/lib/api/backend-client",
      "@/lib/api/admin-bff",
      "@/lib/config/env",
    ];
    for (const sub of ["components", "features"]) {
      const files = walkFiles(path.join(srcRoot, sub));
      for (const file of files) {
        const text = fs.readFileSync(file, "utf8");
        for (const mod of restricted) {
          expect(text, `${file} must not import ${mod}`).not.toContain(mod);
        }
      }
    }
  });

  it("clears session state automatically on expiry timer without a new API request", async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-12T10:00:00Z"));

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/auth/session")) {
        return new Response(
          JSON.stringify({
            authenticated: true,
            workspace: {
              id: "11111111-1111-1111-1111-111111111111",
              name: "Expiring WS",
              slug: "exp-ws",
              created_by_user_id: null,
              is_active: true,
              created_at: "2026-12-12T00:00:00Z",
              updated_at: "2026-12-12T00:00:00Z",
            },
            workspaces: [],
            expires_at: "2026-12-12T10:00:05Z",
            key_prefix: "ed_test_12345678",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({
          reachable: true,
          health: { status: "ok", app: "EvidenceDesk", environment: "test", version: "0.1.0" },
          readiness: {
            status: "ready",
            database: "connected",
            app: "EvidenceDesk",
            environment: "test",
            version: "0.1.0",
          },
          readiness_status_code: 200,
          error_message: null,
          request_id: "req-h",
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    });

    render(
      <Providers>
        <AppShell>
          <div>Child Content</div>
        </AppShell>
      </Providers>
    );

    await act(async () => {
      await vi.advanceTimersByTimeAsync(100);
    });
    expect(screen.getByText(/Expiring WS/i)).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5200);
    });
    expect(screen.getByText("No Workspace Connected")).toBeInTheDocument();
  });

  it("supports ready-document pagination beyond 50 and surfaces invalid citation-validation warning", async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/auth/session")) {
        return new Response(
          JSON.stringify({
            authenticated: true,
            workspace: {
              id: "11111111-1111-1111-1111-111111111111",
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
      if (url.includes("/api/backend/documents")) {
        return new Response(
          JSON.stringify({
            items: [
              {
                id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                original_filename: "doc_page_item.md",
                content_type: "text/markdown",
                size_bytes: 120,
                sha256: "abc",
                status: "ready",
                created_at: "2026-12-12T00:00:00Z",
                updated_at: "2026-12-12T00:00:00Z",
              },
            ],
            total: 75,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url.includes("/api/backend/qa/answer")) {
        return new Response(
          JSON.stringify({
            query: "Test?",
            answer: "Partial answer [1].",
            is_abstained: false,
            abstention_reason: null,
            abstention_tier: null,
            has_citations: true,
            is_valid_citations: false,
            citations: [],
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(null, { status: 404 });
    });

    render(
      <QueryClientProvider client={qc}>
        <Providers>
          <AskWorkspace />
        </Providers>
      </QueryClientProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/75 discoverable/i)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Next 50" })).toBeEnabled();
    });

    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "Test?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask Question" }));

    await waitFor(() => {
      expect(screen.getByText("Citation validation warning")).toBeInTheDocument();
    });
  });
});
