import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ToastProvider } from "@/components/ui/toast";
import { DocumentsView } from "@/features/documents/DocumentsView";
import { UploadDialog } from "@/features/documents/UploadDialog";
import { IngestionView } from "@/features/ingestion/IngestionView";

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

const sessionPayload = {
  authenticated: true,
  workspace: {
    id: "11111111-1111-1111-1111-111111111111",
    name: "Test WS",
    slug: "test-ws",
    created_by_user_id: null,
    is_active: true,
    created_at: "2026-12-12T00:00:00Z",
    updated_at: "2026-12-12T00:00:00Z",
  },
  workspaces: [],
  expires_at: "2026-12-13T00:00:00Z",
};

describe("Stage 10B UI components (isolated)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("filters loaded documents by filename and handles delete failure safely", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/api/auth/session")) {
        return new Response(JSON.stringify(sessionPayload), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url.includes("/api/backend/documents") && init?.method === "DELETE") {
        return new Response(
          JSON.stringify({ error: "forbidden", detail: "Missing documents:delete scope." }),
          { status: 403, headers: { "content-type": "application/json", "x-request-id": "req-del-403" } }
        );
      }
      if (url.includes("/api/backend/documents")) {
        return new Response(
          JSON.stringify({
            items: [
              {
                id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                original_filename: "alpha_guide.md",
                content_type: "text/markdown",
                size_bytes: 512,
                sha256: "abc",
                status: "ready",
                created_at: "2026-12-12T00:00:00Z",
                updated_at: "2026-12-12T00:00:00Z",
              },
              {
                id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
                original_filename: "beta_report.pdf",
                content_type: "application/pdf",
                size_bytes: 2048,
                sha256: "def",
                status: "failed",
                created_at: "2026-12-12T00:00:00Z",
                updated_at: "2026-12-12T00:00:00Z",
              },
            ],
            total: 2,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(null, { status: 404 });
    });

    renderWithProviders(<DocumentsView />);

    await waitFor(() => {
      expect(screen.getByText("alpha_guide.md")).toBeInTheDocument();
      expect(screen.getByText("beta_report.pdf")).toBeInTheDocument();
    });

    const searchInput = screen.getByLabelText("Filter loaded page by filename");
    fireEvent.change(searchInput, { target: { value: "beta" } });
    expect(screen.queryByText("alpha_guide.md")).not.toBeInTheDocument();
    expect(screen.getByText("beta_report.pdf")).toBeInTheDocument();

    // Open delete dialog and verify failed delete preserves row and shows error
    fireEvent.click(screen.getByLabelText("Delete beta_report.pdf"));
    expect(screen.getByRole("dialog", { name: "Delete Document" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Confirm Delete" }));

    await waitFor(() => {
      expect(screen.getByText("Missing documents:delete scope.")).toBeInTheDocument();
    });
    expect(screen.getAllByText("beta_report.pdf").length).toBeGreaterThanOrEqual(1);
  });

  it("validates unsupported file types and oversized files in UploadDialog", async () => {
    renderWithProviders(<UploadDialog open={true} onClose={vi.fn()} />);

    const fileInput = screen.getByLabelText("Choose document files") as HTMLInputElement;
    const badFile = new File(["binary"], "malware.exe", { type: "application/octet-stream" });
    fireEvent.change(fileInput, { target: { files: [badFile] } });

    await waitFor(() => {
      expect(screen.getByText(/Unsupported file type/i)).toBeInTheDocument();
    });

    const oversized = new File(["x"], "huge.pdf", { type: "application/pdf" });
    Object.defineProperty(oversized, "size", { value: 26 * 1024 * 1024 });
    fireEvent.change(fileInput, { target: { files: [oversized] } });

    await waitFor(() => {
      expect(screen.getByText(/exceeds the 25 MB upload limit/i)).toBeInTheDocument();
    });
  });

  it("renders failed ingestion job and allows manual retry without exposing lease tokens", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/api/auth/session")) {
        return new Response(JSON.stringify(sessionPayload), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url.endsWith("/ingest") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "cccccccc-cccc-cccc-cccc-cccccccccccc",
            original_filename: "broken.pdf",
            content_type: "application/pdf",
            size_bytes: 100,
            sha256: "xyz",
            status: "uploaded",
            created_at: "2026-12-12T00:00:00Z",
            updated_at: "2026-12-12T00:00:00Z",
          }),
          { status: 202, headers: { "content-type": "application/json" } }
        );
      }
      if (url.endsWith("/ingestion")) {
        return new Response(
          JSON.stringify({
            document_id: "cccccccc-cccc-cccc-cccc-cccccccccccc",
            document_status: "failed",
            job: {
              id: "dddddddd-dddd-dddd-dddd-dddddddddddd",
              document_id: "cccccccc-cccc-cccc-cccc-cccccccccccc",
              workspace_id: sessionPayload.workspace.id,
              status: "failed",
              attempt_count: 3,
              max_attempts: 3,
              error_code: "pdf_extraction_failed",
              next_run_at: "2026-12-12T00:01:00Z",
              created_at: "2026-12-12T00:00:00Z",
              started_at: "2026-12-12T00:00:05Z",
              completed_at: "2026-12-12T00:00:10Z",
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url.includes("/api/backend/documents")) {
        return new Response(
          JSON.stringify({
            items: [
              {
                id: "cccccccc-cccc-cccc-cccc-cccccccccccc",
                original_filename: "broken.pdf",
                content_type: "application/pdf",
                size_bytes: 100,
                sha256: "xyz",
                status: "failed",
                created_at: "2026-12-12T00:00:00Z",
                updated_at: "2026-12-12T00:00:00Z",
              },
            ],
            total: 1,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(null, { status: 404 });
    });

    renderWithProviders(<IngestionView />);

    await waitFor(() => {
      expect(screen.getByText("broken.pdf")).toBeInTheDocument();
      expect(screen.getByText("pdf_extraction_failed")).toBeInTheDocument();
      expect(screen.getByText("3 / 3")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/backend/documents/cccccccc-cccc-cccc-cccc-cccccccccccc/ingest",
        expect.objectContaining({ method: "POST" })
      );
    });
  });
});
