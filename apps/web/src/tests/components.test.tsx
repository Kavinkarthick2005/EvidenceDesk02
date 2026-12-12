import React from "react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ToastProvider } from "@/components/ui/toast";
import { OverviewDashboard } from "@/features/overview/OverviewDashboard";

vi.mock("next/link", () => ({
  default: ({ href, children }: { href: string; children: React.ReactNode }) => (
    <a href={href}>{children}</a>
  ),
}));

function renderWithProviders(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <ToastProvider>{ui}</ToastProvider>
    </QueryClientProvider>
  );
}

describe("OverviewDashboard (isolated component tests)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders empty workspace state when authenticated with 0 documents", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/backend/health")) {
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
            request_id: "req-h-1",
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url.includes("/api/auth/session")) {
        return new Response(
          JSON.stringify({
            authenticated: true,
            workspace: {
              id: "11111111-1111-1111-1111-111111111111",
              name: "Demo Workspace",
              slug: "demo-ws",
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
        return new Response(JSON.stringify({ items: [], total: 0 }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(null, { status: 404 });
    });

    renderWithProviders(<OverviewDashboard />);

    await waitFor(() => {
      expect(screen.getByText("Demo Workspace")).toBeInTheDocument();
      expect(screen.getByText("This workspace has no documents yet")).toBeInTheDocument();
    });
  });
});
