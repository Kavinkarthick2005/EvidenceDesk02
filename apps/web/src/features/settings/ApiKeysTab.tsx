"use client";

import * as React from "react";
import { useRouter } from "next/navigation";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { KeyRound, Plus, RefreshCw, Trash2 } from "lucide-react";
import {
  BffClientError,
  createBffApiKey,
  fetchBffApiKeys,
  revokeBffApiKey,
  rotateBffApiKey,
} from "@/lib/api/bff-client";
import { formatDateTime } from "@/lib/utils";
import type { APIKeyMetadataResponse } from "@/types/api";
import { StatusBadge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog } from "@/components/ui/dialog";
import { EmptyState } from "@/components/ui/empty-state";
import { ErrorState } from "@/components/ui/error-state";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useToast } from "@/components/ui/toast";
import {
  OneTimeSecretDialog,
  type OneTimeSecretPayload,
} from "@/features/settings/OneTimeSecretDialog";

const AVAILABLE_SCOPES: Array<{ scope: string; label: string }> = [
  { scope: "documents:read", label: "Read documents & ingestion status" },
  { scope: "documents:write", label: "Upload & trigger document ingestion" },
  { scope: "documents:delete", label: "Delete documents & indexed evidence" },
  { scope: "qa:answer", label: "Ask grounded QA questions" },
  { scope: "workspace:read", label: "Read workspace metadata" },
  { scope: "workspace:admin", label: "Update workspace metadata/status (owner)" },
  { scope: "members:read", label: "List workspace members" },
  { scope: "members:write", label: "Add/update/revoke workspace members" },
  { scope: "api_keys:read", label: "List API key metadata" },
  { scope: "api_keys:write", label: "Issue, rotate, and revoke API keys" },
  { scope: "audit:read", label: "Read workspace audit logs" },
];

export function ApiKeysTab({
  workspaceId,
  sessionKeyPrefix,
}: {
  workspaceId: string;
  sessionKeyPrefix: string | null | undefined;
}) {
  const router = useRouter();
  const queryClient = useQueryClient();
  const { pushToast } = useToast();

  // Ephemeral one-time secret state — never stored in TanStack Query, localStorage, or toasts.
  const [oneTimeSecret, setOneTimeSecret] = React.useState<OneTimeSecretPayload | null>(null);

  const [createOpen, setCreateOpen] = React.useState(false);
  const [keyName, setKeyName] = React.useState("");
  const [selectedScopes, setSelectedScopes] = React.useState<string[]>([
    "documents:read",
    "qa:answer",
    "workspace:read",
  ]);
  const [creating, setCreating] = React.useState(false);

  const [rotateTarget, setRotateTarget] = React.useState<APIKeyMetadataResponse | null>(null);
  const [graceSeconds, setGraceSeconds] = React.useState("300");
  const [rotating, setRotating] = React.useState(false);

  const [revokeTarget, setRevokeTarget] = React.useState<APIKeyMetadataResponse | null>(null);
  const [revoking, setRevoking] = React.useState(false);

  const [opError, setOpError] = React.useState<{
    message: string;
    requestId?: string | null;
  } | null>(null);

  const activeWorkspaceRef = React.useRef(workspaceId);

  React.useEffect(() => {
    activeWorkspaceRef.current = workspaceId;
    setOneTimeSecret(null);
    return () => setOneTimeSecret(null);
  }, [workspaceId]);

  const keysQuery = useQuery({
    queryKey: ["settings", "api-keys", workspaceId],
    queryFn: () => fetchBffApiKeys(workspaceId, 0, 50),
  });

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (creating || !keyName.trim() || selectedScopes.length === 0) {
      return;
    }
    const reqWorkspace = workspaceId;
    setCreating(true);
    setOpError(null);
    try {
      const created = await createBffApiKey(workspaceId, {
        name: keyName.trim(),
        scopes: selectedScopes,
      });
      if (activeWorkspaceRef.current !== reqWorkspace) {
        return;
      }
      setKeyName("");
      setCreateOpen(false);
      setOneTimeSecret({
        name: created.name,
        key: created.key,
        key_prefix: created.key_prefix,
        scopes: created.scopes,
        expires_at: created.expires_at,
      });
      await queryClient.invalidateQueries({ queryKey: ["settings", "api-keys", workspaceId] });
    } catch (err) {
      setOpError(
        err instanceof BffClientError
          ? { message: err.message, requestId: err.requestId }
          : { message: "Unable to create API key." }
      );
    } finally {
      setCreating(false);
    }
  };

  const handleRotate = async () => {
    if (!rotateTarget || rotating) {
      return;
    }
    const reqWorkspace = workspaceId;
    setRotating(true);
    setOpError(null);
    const parsedGrace = Math.min(3600, Math.max(0, Number.parseInt(graceSeconds, 10) || 0));
    try {
      const rotated = await rotateBffApiKey(workspaceId, rotateTarget.id, {
        grace_period_seconds: parsedGrace,
      });
      if (activeWorkspaceRef.current !== reqWorkspace) {
        return;
      }
      setRotateTarget(null);
      setOneTimeSecret({
        name: rotated.name,
        key: rotated.key,
        key_prefix: rotated.key_prefix,
        scopes: rotated.scopes,
        expires_at: rotated.expires_at,
      });
      await queryClient.invalidateQueries({ queryKey: ["settings", "api-keys", workspaceId] });
    } catch (err) {
      setOpError(
        err instanceof BffClientError
          ? { message: err.message, requestId: err.requestId }
          : { message: "Unable to rotate API key." }
      );
    } finally {
      setRotating(false);
    }
  };

  const handleRevoke = async () => {
    if (!revokeTarget || revoking) {
      return;
    }
    setRevoking(true);
    setOpError(null);
    try {
      const res = await revokeBffApiKey(workspaceId, revokeTarget.id);
      setRevokeTarget(null);
      if (res.session_invalidated) {
        setOneTimeSecret(null);
        await queryClient.invalidateQueries({ queryKey: ["session"] });
        queryClient.removeQueries({ queryKey: ["documents"] });
        queryClient.removeQueries({ queryKey: ["ingestion"] });
        queryClient.removeQueries({ queryKey: ["settings"] });
        pushToast({
          title: "Current session key revoked",
          description: "Your BFF session was terminated. Reconnect with a valid key.",
          tone: "info",
        });
        router.push("/connect");
        return;
      }
      await queryClient.invalidateQueries({ queryKey: ["settings", "api-keys", workspaceId] });
      pushToast({
        title: "API key revoked",
        description: `Prefix ${res.key_prefix} is no longer valid.`,
        tone: "info",
      });
    } catch (err) {
      setOpError(
        err instanceof BffClientError
          ? { message: err.message, requestId: err.requestId }
          : { message: "Unable to revoke API key." }
      );
    } finally {
      setRevoking(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Workspace API Keys
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Plaintext secrets are never stored or returned in listings. Backend enforces scope intersection.
          </p>
        </div>
        <Button size="sm" onClick={() => setCreateOpen(true)}>
          <Plus className="h-3.5 w-3.5" />
          <span>Issue API Key</span>
        </Button>
      </div>

      {opError ? (
        <ErrorState
          title="API key operation failed"
          message={opError.message}
          requestId={opError.requestId}
        />
      ) : null}

      <Card>
        <CardHeader>
          <CardTitle>Issued Keys ({keysQuery.data?.total ?? 0})</CardTitle>
          <CardDescription>
            Non-secret metadata only. Current session key is badged when its prefix matches.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {keysQuery.isLoading ? (
            <div className="space-y-2">
              <Skeleton className="h-9 w-full" />
              <Skeleton className="h-9 w-full" />
            </div>
          ) : keysQuery.isError ? (
            <ErrorState
              title="Unable to load API keys"
              message={
                keysQuery.error instanceof BffClientError
                  ? keysQuery.error.message
                  : "Failed to list API keys."
              }
              requestId={
                keysQuery.error instanceof BffClientError ? keysQuery.error.requestId : null
              }
              onRetry={() => void keysQuery.refetch()}
            />
          ) : !keysQuery.data || keysQuery.data.items.length === 0 ? (
            <EmptyState
              icon={<KeyRound className="h-5 w-5" />}
              title="No API keys found"
              description="Issue a scoped API key for this workspace."
            />
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Name / Prefix</TableHead>
                  <TableHead>Scopes</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Expires</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {keysQuery.data.items.map((k) => {
                  const isCurrent = Boolean(sessionKeyPrefix) && k.key_prefix === sessionKeyPrefix;
                  const isExpired = Boolean(
                    k.expires_at && new Date(k.expires_at).getTime() <= Date.now()
                  );
                  return (
                    <TableRow key={k.id}>
                      <TableCell>
                        <div className="font-medium text-slate-900 dark:text-slate-100">
                          {k.name}
                          {isCurrent ? (
                            <StatusBadge tone="navy" className="ml-2">
                              Current Session
                            </StatusBadge>
                          ) : null}
                        </div>
                        <div className="font-mono text-[11px] text-slate-500">
                          {k.key_prefix} · User {k.user_id.slice(0, 8)}…
                        </div>
                      </TableCell>
                      <TableCell className="max-w-[220px] font-mono text-[11px]">
                        {k.scopes.join(", ")}
                      </TableCell>
                      <TableCell>
                        {!k.is_active || k.revoked_at ? (
                          <StatusBadge tone="danger">
                            {k.replaced_by_key_id ? "Rotated" : "Revoked"}
                          </StatusBadge>
                        ) : isExpired ? (
                          <StatusBadge tone="warning">Expired</StatusBadge>
                        ) : (
                          <StatusBadge tone="success">Active</StatusBadge>
                        )}
                      </TableCell>
                      <TableCell>{formatDateTime(k.expires_at)}</TableCell>
                      <TableCell className="text-right">
                        {k.is_active && !k.revoked_at && !isExpired ? (
                          <div className="inline-flex items-center gap-1">
                            <Button
                              variant="secondary"
                              size="sm"
                              onClick={() => setRotateTarget(k)}
                            >
                              <RefreshCw className="h-3 w-3" />
                              <span>Rotate</span>
                            </Button>
                            <Button
                              variant="ghost"
                              size="sm"
                              aria-label={`Revoke key ${k.name}`}
                              onClick={() => setRevokeTarget(k)}
                            >
                              <Trash2 className="h-3.5 w-3.5 text-red-600" />
                              <span>Revoke</span>
                            </Button>
                          </div>
                        ) : (
                          <span className="text-[11px] text-slate-400">—</span>
                        )}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      {/* Create API Key Dialog */}
      <Dialog
        open={createOpen}
        onClose={() => {
          if (!creating) {
            setCreateOpen(false);
          }
        }}
        title="Issue Workspace API Key"
        description="Requested scopes are bounded by your role permissions on the backend."
      >
        <form onSubmit={handleCreate} className="space-y-4 text-xs">
          <div className="space-y-1">
            <label htmlFor="new-key-name" className="block font-medium">
              Key Name
            </label>
            <Input
              id="new-key-name"
              placeholder="e.g., CI Document Reader"
              maxLength={100}
              value={keyName}
              onChange={(e) => setKeyName(e.target.value)}
              disabled={creating}
              required
            />
          </div>

          <div className="space-y-1.5">
            <span className="block font-medium">Scopes</span>
            <div className="max-h-44 space-y-1 overflow-y-auto rounded border border-slate-200 p-2.5 dark:border-slate-800">
              {AVAILABLE_SCOPES.map((item) => {
                const checked = selectedScopes.includes(item.scope);
                return (
                  <label key={item.scope} className="flex items-start gap-2">
                    <input
                      type="checkbox"
                      checked={checked}
                      disabled={creating}
                      onChange={(e) => {
                        setSelectedScopes((prev) =>
                          e.target.checked
                            ? [...prev, item.scope]
                            : prev.filter((s) => s !== item.scope)
                        );
                      }}
                    />
                    <span>
                      <code className="font-mono font-semibold">{item.scope}</code> — {item.label}
                    </span>
                  </label>
                );
              })}
            </div>
          </div>

          <div className="flex justify-end gap-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={creating}
              onClick={() => setCreateOpen(false)}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              size="sm"
              disabled={creating || !keyName.trim() || selectedScopes.length === 0}
            >
              {creating ? "Issuing..." : "Issue Key"}
            </Button>
          </div>
        </form>
      </Dialog>

      {/* Rotate API Key Dialog */}
      <Dialog
        open={Boolean(rotateTarget)}
        onClose={() => {
          if (!rotating) {
            setRotateTarget(null);
          }
        }}
        title="Rotate API Key"
        description="Creates a successor credential and schedules revocation of the current key after the bounded grace period."
      >
        {rotateTarget ? (
          <div className="space-y-4 text-xs">
            <p className="font-mono">
              Target: {rotateTarget.name} ({rotateTarget.key_prefix})
            </p>
            {sessionKeyPrefix && rotateTarget.key_prefix === sessionKeyPrefix ? (
              <p className="rounded border border-amber-200 bg-amber-50 p-2.5 text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-200">
                This key authenticates your current BFF session. Rotating it will NOT silently replace your session credential; reconnect with the new secret afterward.
              </p>
            ) : null}
            <div className="space-y-1">
              <label htmlFor="rotate-grace" className="block font-medium">
                Grace Period (seconds, 0–3600)
              </label>
              <Input
                id="rotate-grace"
                type="number"
                min={0}
                max={3600}
                value={graceSeconds}
                onChange={(e) => setGraceSeconds(e.target.value)}
                disabled={rotating}
              />
            </div>
            <div className="flex justify-end gap-2">
              <Button
                variant="secondary"
                size="sm"
                disabled={rotating}
                onClick={() => setRotateTarget(null)}
              >
                Cancel
              </Button>
              <Button size="sm" disabled={rotating} onClick={() => void handleRotate()}>
                {rotating ? "Rotating..." : "Confirm Rotate"}
              </Button>
            </div>
          </div>
        ) : null}
      </Dialog>

      {/* Revoke API Key Dialog */}
      <Dialog
        open={Boolean(revokeTarget)}
        onClose={() => {
          if (!revoking) {
            setRevokeTarget(null);
          }
        }}
        title="Revoke API Key"
        description="Revoking this API key immediately terminates its access to EvidenceDesk."
      >
        {revokeTarget ? (
          <div className="space-y-4 text-xs">
            <p className="font-mono">
              Key: {revokeTarget.name} ({revokeTarget.key_prefix})
            </p>
            {sessionKeyPrefix && revokeTarget.key_prefix === sessionKeyPrefix ? (
              <p className="rounded border border-red-200 bg-red-50 p-2.5 text-red-900 dark:border-red-900/60 dark:bg-red-950/30 dark:text-red-200">
                Warning: This is your current BFF session key. Revoking it will immediately end your session and redirect you to /connect.
              </p>
            ) : null}
            <div className="flex justify-end gap-2">
              <Button
                variant="secondary"
                size="sm"
                disabled={revoking}
                onClick={() => setRevokeTarget(null)}
              >
                Cancel
              </Button>
              <Button
                variant="danger"
                size="sm"
                disabled={revoking}
                onClick={() => void handleRevoke()}
              >
                {revoking ? "Revoking..." : "Confirm Revoke"}
              </Button>
            </div>
          </div>
        ) : null}
      </Dialog>

      <OneTimeSecretDialog secret={oneTimeSecret} onClose={() => setOneTimeSecret(null)} />
    </div>
  );
}
