import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { InspectorProvider } from "@/components/layout/InspectorContext";
import { ToastProvider } from "@/components/ui/toast";
import { SafeAnswerText } from "@/features/qa/SafeAnswerText";
import { EvidenceInspector } from "@/features/qa/EvidenceInspector";
import { AskWorkspace } from "@/features/qa/AskWorkspace";

vi.mock("next/link", () => ({
  default: ({ href, children }: { href: string; children: React.ReactNode }) => (
    <a href={href}>{children}</a>
  ),
}));

function renderWithProviders(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <InspectorProvider>
        <ToastProvider>{ui}</ToastProvider>
      </InspectorProvider>
    </QueryClientProvider>
  );
}

describe("Stage 10C QA UI & XSS safety", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders SafeAnswerText without executing HTML/scripts/images and handles unmapped markers", () => {
    const onSelect = vi.fn();
    const malicious =
      'Fact one [1]. <script>window.__xss=1</script> <img src="https://evil.example/a.png" onerror="alert(1)"> [click](javascript:alert(1)) Unmapped [99].';

    const { container } = render(
      <SafeAnswerText
        text={malicious}
        citations={[
          {
            marker: "[1]",
            marker_id: 1,
            chunk_id: "c1",
            document_id: "d1",
            document_filename: "doc.md",
            chunk_index: 0,
            text: "Safe excerpt",
            score: 0.88,
          },
        ]}
        selectedMarkerId={null}
        onSelectCitation={onSelect}
      />
    );

    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector('a[href^="javascript:"]')).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /Inspect citation 1/i }));
    expect(onSelect).toHaveBeenCalledWith(1);
    expect(screen.getByTitle("Unmapped citation marker")).toHaveTextContent("[99]");
  });

  it("displays multiple citations and missing-metadata fallback in EvidenceInspector", () => {
    const onSelect = vi.fn();
    render(
      <EvidenceInspector
        citations={[
          {
            marker: "[1]",
            marker_id: 1,
            chunk_id: "c1",
            document_id: "d1",
            document_filename: "a.md",
            chunk_index: 0,
            text: "First excerpt",
            score: 0.9,
          },
          {
            marker: "[2]",
            marker_id: 2,
            chunk_id: "c2",
            document_id: "d2",
            document_filename: "b.pdf",
            chunk_index: 3,
            text: "Second excerpt",
            score: 0.75,
            page_number: 4,
            heading: "Thermal",
          },
        ]}
        selectedMarkerId={2}
        onSelectCitation={onSelect}
        strategyUsed="hybrid_rrf"
      />
    );

    expect(screen.getByText("First excerpt")).toBeInTheDocument();
    expect(screen.getByText("Second excerpt")).toBeInTheDocument();
    expect(screen.getByText("Page 4")).toBeInTheDocument();
    expect(screen.getByText("Thermal")).toBeInTheDocument();
  });

  it("submits grounded QA, renders abstention state, and handles copy", async () => {
    Object.assign(navigator, {
      clipboard: { writeText: vi.fn().mockResolvedValue(undefined) },
    });

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/auth/session")) {
        return new Response(
          JSON.stringify({
            authenticated: true,
            workspace: {
              id: "11111111-1111-1111-1111-111111111111",
              name: "QA WS",
              slug: "qa-ws",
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
                original_filename: "helios.md",
                content_type: "text/markdown",
                size_bytes: 200,
                sha256: "abc",
                status: "ready",
                created_at: "2026-12-12T00:00:00Z",
                updated_at: "2026-12-12T00:00:00Z",
              },
            ],
            total: 1,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url.includes("/api/backend/qa/answer")) {
        return new Response(
          JSON.stringify({
            query: "Who is the CEO?",
            answer: "I cannot answer this question based on the provided evidence.",
            is_abstained: true,
            abstention_reason: "insufficient_evidence",
            abstention_tier: "tier_2_generator_gate",
            has_citations: false,
            is_valid_citations: true,
            citations: [],
          }),
          {
            status: 200,
            headers: { "content-type": "application/json", "x-request-id": "req-abs-1" },
          }
        );
      }
      return new Response(null, { status: 404 });
    });

    renderWithProviders(<AskWorkspace />);

    await waitFor(() => {
      expect(screen.getByText("helios.md")).toBeInTheDocument();
    });

    const input = screen.getByLabelText("Question");
    fireEvent.change(input, { target: { value: "Who is the CEO?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask Question" }));

    await waitFor(() => {
      expect(screen.getByText(/Abstained \(Insufficient Evidence\)/i)).toBeInTheDocument();
      expect(screen.getByText("insufficient_evidence")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Copy answer" }));
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
      "I cannot answer this question based on the provided evidence."
    );
  });
});
