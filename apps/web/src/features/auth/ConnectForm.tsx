"use client";

import * as React from "react";
import { useRouter } from "next/navigation";
import { useQueryClient } from "@tanstack/react-query";
import { KeyRound, LockKeyhole } from "lucide-react";
import { BffClientError, connectBffSession } from "@/lib/api/bff-client";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { ErrorState } from "@/components/ui/error-state";
import { useToast } from "@/components/ui/toast";

export function ConnectForm() {
  const router = useRouter();
  const queryClient = useQueryClient();
  const { pushToast } = useToast();

  const [apiKey, setApiKey] = React.useState("");
  const [workspaceId, setWorkspaceId] = React.useState("");
  const [submitting, setSubmitting] = React.useState(false);
  const [errorState, setErrorState] = React.useState<{
    message: string;
    requestId?: string | null;
  } | null>(null);

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setErrorState(null);

    const trimmedKey = apiKey.trim();
    const trimmedWorkspace = workspaceId.trim();
    if (!trimmedKey) {
      setErrorState({ message: "Please enter a workspace API key." });
      return;
    }

    setSubmitting(true);
    try {
      const session = await connectBffSession({
        api_key: trimmedKey,
        workspace_id: trimmedWorkspace || null,
      });
      setApiKey("");
      await queryClient.invalidateQueries({ queryKey: ["session"] });
      queryClient.removeQueries({ queryKey: ["documents"] });
      queryClient.removeQueries({ queryKey: ["ingestion"] });
      pushToast({
        title: "Workspace connected",
        description: session.workspace
          ? `Active workspace: ${session.workspace.name}`
          : "Session established.",
        tone: "success",
      });
      router.push("/");
    } catch (err) {
      if (err instanceof BffClientError) {
        setErrorState({
          message: err.message,
          requestId: err.requestId,
        });
      } else {
        setErrorState({
          message: "Unable to connect to the EvidenceDesk session service.",
        });
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Card className="mx-auto max-w-lg">
      <CardHeader>
        <div className="flex items-center gap-2">
          <KeyRound className="h-4 w-4 text-[#1e3a5f] dark:text-blue-400" />
          <CardTitle>Connect to EvidenceDesk Workspace</CardTitle>
        </div>
        <CardDescription>
          Enter a scoped workspace API key. Credentials are validated against the backend and stored only in a server-side HttpOnly session.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <form onSubmit={handleSubmit} className="space-y-4">
          {errorState ? (
            <ErrorState
              title="Connection failed"
              message={errorState.message}
              requestId={errorState.requestId}
            />
          ) : null}

          <div className="space-y-1.5">
            <label
              htmlFor="api-key-input"
              className="block text-xs font-medium text-slate-700 dark:text-slate-300"
            >
              Workspace API Key
            </label>
            <Input
              id="api-key-input"
              type="password"
              autoComplete="off"
              placeholder="ed_..."
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              hasError={Boolean(errorState)}
              disabled={submitting}
              required
            />
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="workspace-id-input"
              className="block text-xs font-medium text-slate-700 dark:text-slate-300"
            >
              Workspace ID <span className="text-slate-400">(optional UUID)</span>
            </label>
            <Input
              id="workspace-id-input"
              type="text"
              autoComplete="off"
              placeholder="Defaults to the API key's bound workspace"
              value={workspaceId}
              onChange={(e) => setWorkspaceId(e.target.value)}
              disabled={submitting}
            />
          </div>

          <div className="flex items-center justify-between gap-3 rounded-md bg-slate-50 px-3 py-2.5 text-[11px] text-slate-600 dark:bg-slate-950 dark:text-slate-400">
            <span className="flex items-center gap-1.5">
              <LockKeyhole className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
              Never stored in localStorage, sessionStorage, or client bundles.
            </span>
          </div>

          <Button type="submit" className="w-full" disabled={submitting}>
            {submitting ? "Validating credentials..." : "Connect Workspace"}
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}
