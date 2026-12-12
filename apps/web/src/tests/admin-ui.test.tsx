import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ToastProvider } from "@/components/ui/toast";
import { OneTimeSecretDialog } from "@/features/settings/OneTimeSecretDialog";
import { MembersTab } from "@/features/settings/MembersTab";
import { ApiKeysTab } from "@/features/settings/ApiKeysTab";
import { AuditLogsTab } from "@/features/settings/AuditLogsTab";

const pushMock = vi.fn();
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: pushMock }),
}));

function renderWithProviders(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <ToastProvider>{ui}</ToastProvider>
    </QueryClientProvider>
  );
}

const WS_ID = "11111111-1111-1111-1111-111111111111";

describe("Stage 10D Administration UI components", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    pushMock.mockReset();
  });

  it("displays one-time secret, copies only on user click, and requires acknowledgement to close", async () => {
    Object.assign(navigator, {
      clipboard: { writeText: vi.fn().mockResolvedValue(undefined) },
    });
    const onClose = vi.fn();

    renderWithProviders(
      <OneTimeSecretDialog
        secret={{
          name: "Temp Key",
          key: "ed_test_a1b2c3d4_ephemeral_dummy_secret",
          key_prefix: "ed_test_a1b2c3d4",
          scopes: ["documents:read"],
          expires_at: null,
        }}
        onClose={onClose}
      />
    );

    expect(screen.getByTestId("one-time-secret-value")).toHaveTextContent(
      "ed_test_a1b2c3d4_ephemeral_dummy_secret"
    );
    expect(navigator.clipboard.writeText).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
      "ed_test_a1b2c3d4_ephemeral_dummy_secret"
    );

    const doneBtn = screen.getByRole("button", { name: /Done & Clear Secret/i });
    expect(doneBtn).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox"));
    expect(doneBtn).toBeEnabled();
    fireEvent.click(doneBtn);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("handles last-owner conflict on MembersTab without optimistic updates", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/members/") && init?.method === "PATCH") {
        return new Response(
          JSON.stringify({ detail: "Cannot demote the last active workspace owner." }),
          { status: 409, headers: { "content-type": "application/json", "x-request-id": "req-409" } }
        );
      }
      return new Response(
        JSON.stringify({
          items: [
            {
              id: "m1",
              workspace_id: WS_ID,
              user_id: "22222222-2222-2222-2222-222222222222",
              role: "owner",
              is_active: true,
              created_at: "2026-12-12T00:00:00Z",
              updated_at: "2026-12-12T00:00:00Z",
            },
          ],
          total: 1,
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    });

    renderWithProviders(<MembersTab workspaceId={WS_ID} />);
    await waitFor(() => {
      expect(screen.getByText("22222222-2222-2222-2222-222222222222")).toBeInTheDocument();
    });

    fireEvent.change(
      screen.getByLabelText("Role for user 22222222-2222-2222-2222-222222222222"),
      { target: { value: "viewer" } }
    );

    await waitFor(() => {
      expect(
        screen.getByText("Cannot demote the last active workspace owner.")
      ).toBeInTheDocument();
    });
  });

  it("badges Current Session key, revokes it, and redirects to /connect", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/api-keys/") && init?.method === "DELETE") {
        return new Response(
          JSON.stringify({
            id: "k1",
            key_prefix: "ed_test_aabbccdd",
            name: "Primary Key",
            user_id: "u1",
            workspace_id: WS_ID,
            scopes: ["api_keys:write"],
            is_active: false,
            expires_at: null,
            revoked_at: "2026-12-12T00:00:00Z",
            last_used_at: null,
            replaced_by_key_id: null,
            created_at: "2026-12-12T00:00:00Z",
            session_invalidated: true,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({
          items: [
            {
              id: "k1",
              key_prefix: "ed_test_aabbccdd",
              name: "Primary Key",
              user_id: "22222222-2222-2222-2222-222222222222",
              workspace_id: WS_ID,
              scopes: ["api_keys:write"],
              is_active: true,
              expires_at: null,
              revoked_at: null,
              last_used_at: null,
              replaced_by_key_id: null,
              created_at: "2026-12-12T00:00:00Z",
            },
          ],
          total: 1,
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    });

    renderWithProviders(
      <ApiKeysTab workspaceId={WS_ID} sessionKeyPrefix="ed_test_aabbccdd" />
    );

    await waitFor(() => {
      expect(screen.getByText("Current Session")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Revoke key Primary Key" }));
    expect(screen.getByText(/Warning: This is your current BFF session key/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Confirm Revoke" }));

    await waitFor(() => {
      expect(pushMock).toHaveBeenCalledWith("/connect");
    });
  });

  it("renders audit log entries and unsafe details safely as plain text", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          items: [
            {
              id: "a1",
              workspace_id: WS_ID,
              actor_user_id: "22222222-2222-2222-2222-222222222222",
              actor_api_key_id: null,
              action: "api_key.create",
              target_type: "api_key",
              target_id: "k1",
              outcome: "denied",
              request_id: "req-1",
              details: { note: "<script>alert(1)</script>" },
              created_at: "2026-12-12T00:00:00Z",
            },
          ],
          total: 1,
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      )
    );

    const { container } = renderWithProviders(<AuditLogsTab workspaceId={WS_ID} />);
    await waitFor(() => {
      expect(screen.getByText("api_key.create")).toBeInTheDocument();
      expect(screen.getAllByText("denied").length).toBeGreaterThanOrEqual(2);
    });
    expect(container.querySelector("script")).toBeNull();
  });
});
