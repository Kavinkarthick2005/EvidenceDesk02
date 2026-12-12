"use client";

import * as React from "react";
import Link from "next/link";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { KeyRound, Settings } from "lucide-react";
import { BffClientError, fetchBffSession, updateBffWorkspace } from "@/lib/api/bff-client";
import { cn, formatDateTime } from "@/lib/utils";
import { StatusBadge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { ErrorState } from "@/components/ui/error-state";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { useToast } from "@/components/ui/toast";
import { MembersTab } from "@/features/settings/MembersTab";
import { ApiKeysTab } from "@/features/settings/ApiKeysTab";
import { AuditLogsTab } from "@/features/settings/AuditLogsTab";

type SettingsTab = "general" | "members" | "api-keys" | "audit-logs";

export function SettingsWorkspace() {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const [activeTab, setActiveTab] = React.useState<SettingsTab>("general");
  const [wsName, setWsName] = React.useState("");
  const [savingName, setSavingName] = React.useState(false);
  const [generalError, setGeneralError] = React.useState<{
    message: string;
    requestId?: string | null;
  } | null>(null);

  const sessionQuery = useQuery({
    queryKey: ["session"],
    queryFn: fetchBffSession,
  });

  const session = sessionQuery.data;
  const workspace = session?.workspace ?? null;

  React.useEffect(() => {
    setWsName(workspace?.name ?? "");
  }, [workspace?.id, workspace?.name]);

  const handleRename = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!workspace || savingName || !wsName.trim()) {
      return;
    }
    setSavingName(true);
    setGeneralError(null);
    try {
      await updateBffWorkspace(workspace.id, { name: wsName.trim() });
      await queryClient.invalidateQueries({ queryKey: ["session"] });
      pushToast({
        title: "Workspace updated",
        description: `Renamed workspace to "${wsName.trim()}".`,
        tone: "success",
      });
    } catch (err) {
      setGeneralError(
        err instanceof BffClientError
          ? { message: err.message, requestId: err.requestId }
          : { message: "Unable to update workspace metadata." }
      );
    } finally {
      setSavingName(false);
    }
  };

  if (sessionQuery.isLoading) {
    return (
      <Card>
        <CardContent className="space-y-3 py-6">
          <Skeleton className="h-5 w-48" />
          <Skeleton className="h-4 w-72" />
        </CardContent>
      </Card>
    );
  }

  if (!session?.authenticated || !workspace) {
    return (
      <div className="space-y-6">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Workspace Settings
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Workspace administration, memberships, API keys, and audit logs.
          </p>
        </div>
        <EmptyState
          icon={<KeyRound className="h-5 w-5" />}
          title="No active workspace session"
          description="Connect with a scoped API key to inspect or administer workspace settings."
          action={
            <Link href="/connect">
              <Button size="sm">Connect Workspace</Button>
            </Link>
          }
        />
      </div>
    );
  }

  const tabs: Array<{ id: SettingsTab; label: string }> = [
    { id: "general", label: "General" },
    { id: "members", label: "Members" },
    { id: "api-keys", label: "API Keys" },
    { id: "audit-logs", label: "Audit Logs" },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          Workspace Settings
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Manage <span className="font-medium text-slate-900 dark:text-slate-100">{workspace.name}</span>. Backend authorization remains authoritative for all operations.
        </p>
      </div>

      <div
        role="tablist"
        aria-label="Workspace settings sections"
        className="flex flex-wrap gap-1 border-b border-slate-200 dark:border-slate-800"
      >
        {tabs.map((tab) => {
          const selected = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={selected}
              onClick={() => setActiveTab(tab.id)}
              className={cn(
                "border-b-2 px-4 py-2 text-xs font-medium transition-colors cursor-pointer",
                "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1e3a5f] dark:focus-visible:outline-blue-400",
                selected
                  ? "border-[#1e3a5f] text-[#1e3a5f] dark:border-blue-400 dark:text-blue-400"
                  : "border-transparent text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
              )}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {activeTab === "general" ? (
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Settings className="h-4 w-4 text-[#1e3a5f] dark:text-blue-400" />
                <span>Workspace Metadata</span>
              </CardTitle>
              <CardDescription>
                Updating workspace metadata requires owner-level <code className="font-mono">workspace:admin</code> permission.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              {generalError ? (
                <ErrorState
                  title="Update failed"
                  message={generalError.message}
                  requestId={generalError.requestId}
                />
              ) : null}

              <form onSubmit={handleRename} className="flex flex-wrap items-end gap-3">
                <div className="min-w-[220px] flex-1 space-y-1">
                  <label htmlFor="ws-name-input" className="block text-xs font-medium">
                    Workspace Name
                  </label>
                  <Input
                    id="ws-name-input"
                    value={wsName}
                    maxLength={255}
                    disabled={savingName}
                    onChange={(e) => setWsName(e.target.value)}
                    required
                  />
                </div>
                <Button
                  type="submit"
                  size="sm"
                  disabled={savingName || !wsName.trim() || wsName.trim() === workspace.name}
                >
                  {savingName ? "Saving..." : "Save Name"}
                </Button>
              </form>

              <dl className="grid gap-4 border-t border-slate-100 pt-4 text-xs sm:grid-cols-2 dark:border-slate-800">
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">Workspace ID</dt>
                  <dd className="mt-1 font-mono text-slate-900 dark:text-slate-100">
                    {workspace.id}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">Slug</dt>
                  <dd className="mt-1 font-mono text-slate-900 dark:text-slate-100">
                    {workspace.slug}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">Status</dt>
                  <dd className="mt-1">
                    <StatusBadge tone={workspace.is_active ? "success" : "danger"}>
                      {workspace.is_active ? "Active" : "Inactive"}
                    </StatusBadge>
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500 dark:text-slate-400">Session Expires / Key Prefix</dt>
                  <dd className="mt-1 text-slate-900 dark:text-slate-100">
                    {formatDateTime(session.expires_at)} ·{" "}
                    <span className="font-mono">{session.key_prefix ?? "unknown"}</span>
                  </dd>
                </div>
              </dl>
            </CardContent>
          </Card>
        </div>
      ) : null}

      {activeTab === "members" ? <MembersTab workspaceId={workspace.id} /> : null}
      {activeTab === "api-keys" ? (
        <ApiKeysTab workspaceId={workspace.id} sessionKeyPrefix={session.key_prefix} />
      ) : null}
      {activeTab === "audit-logs" ? <AuditLogsTab workspaceId={workspace.id} /> : null}
    </div>
  );
}
