"use client";

import * as React from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  ArrowRight,
  Database,
  FileText,
  KeyRound,
  MessageSquareText,
  Server,
  Upload,
} from "lucide-react";
import {
  BffClientError,
  fetchBffDocuments,
  fetchBffHealth,
  fetchBffSession,
} from "@/lib/api/bff-client";
import { formatBytes, formatDateTime } from "@/lib/utils";
import type { DocumentStatus } from "@/types/api";
import { StatusBadge, type BadgeTone } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { UploadDialog } from "@/features/documents/UploadDialog";

function statusTone(status: DocumentStatus): BadgeTone {
  switch (status) {
    case "ready":
      return "success";
    case "processing":
    case "uploaded":
      return "warning";
    case "failed":
      return "danger";
    default:
      return "neutral";
  }
}

export function OverviewDashboard() {
  const [uploadOpen, setUploadOpen] = React.useState(false);
  const healthQuery = useQuery({
    queryKey: ["backend-health"],
    queryFn: fetchBffHealth,
  });

  const sessionQuery = useQuery({
    queryKey: ["session"],
    queryFn: fetchBffSession,
  });

  const isAuthenticated = Boolean(sessionQuery.data?.authenticated);

  const documentsQuery = useQuery({
    queryKey: ["documents", sessionQuery.data?.workspace?.id ?? "none"],
    queryFn: () => fetchBffDocuments(0, 10),
    enabled: isAuthenticated,
  });

  const health = healthQuery.data;
  const session = sessionQuery.data;
  const docs = documentsQuery.data;

  const statusCounts = (docs?.items ?? []).reduce<Record<DocumentStatus, number>>(
    (acc, doc) => {
      acc[doc.status] = (acc[doc.status] ?? 0) + 1;
      return acc;
    },
    { uploaded: 0, processing: 0, ready: 0, failed: 0 }
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Workspace Overview
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Live backend readiness, workspace context, and authorized document inventory.
          </p>
        </div>

        {!isAuthenticated ? (
          <Link href="/connect">
            <Button>
              <KeyRound className="h-4 w-4" />
              <span>Connect Workspace</span>
            </Button>
          </Link>
        ) : (
          <Button onClick={() => setUploadOpen(true)}>
            <Upload className="h-4 w-4" />
            <span>Upload Document</span>
          </Button>
        )}
      </div>

      {/* Backend Reachability Alert */}
      {health && !health.reachable ? (
        <ErrorState
          title="Backend service unreachable"
          message={
            health.error_message ||
            "Cannot reach the EvidenceDesk FastAPI backend. Ensure PostgreSQL and uvicorn are running."
          }
          requestId={health.request_id}
          onRetry={() => void healthQuery.refetch()}
        />
      ) : null}

      {/* Top Summary Grid (strictly derived from real responses) */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card>
          <CardHeader className="pb-2">
            <CardDescription className="flex items-center gap-1.5">
              <Server className="h-3.5 w-3.5" />
              Backend Readiness
            </CardDescription>
            <CardTitle className="text-base">
              {healthQuery.isLoading ? (
                <Skeleton className="h-5 w-24" />
              ) : health?.reachable && health.readiness_status_code === 200 ? (
                <StatusBadge tone="success">Ready ({health.readiness?.version ?? "0.1.0"})</StatusBadge>
              ) : health?.reachable ? (
                <StatusBadge tone="warning">
                  Degraded (HTTP {health.readiness_status_code})
                </StatusBadge>
              ) : (
                <StatusBadge tone="danger">Unreachable</StatusBadge>
              )}
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-2 text-xs text-slate-500 dark:text-slate-400">
            {health?.readiness ? (
              <span>
                Env: <span className="font-mono">{health.readiness.environment}</span> · DB:{" "}
                <span className="font-mono">{health.readiness.database}</span>
              </span>
            ) : (
              <span>API readiness does not verify local LLM daemon availability.</span>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription className="flex items-center gap-1.5">
              <Database className="h-3.5 w-3.5" />
              Active Workspace
            </CardDescription>
            <CardTitle className="truncate text-base">
              {sessionQuery.isLoading ? (
                <Skeleton className="h-5 w-32" />
              ) : session?.authenticated && session.workspace ? (
                session.workspace.name
              ) : (
                "Not connected"
              )}
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-2 text-xs text-slate-500 dark:text-slate-400">
            {session?.authenticated && session.workspace ? (
              <span className="font-mono">{session.workspace.slug}</span>
            ) : (
              <span>Connect with a scoped API key to load workspace data.</span>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription className="flex items-center gap-1.5">
              <FileText className="h-3.5 w-3.5" />
              Workspace Documents
            </CardDescription>
            <CardTitle className="text-2xl font-semibold">
              {!isAuthenticated ? (
                "—"
              ) : documentsQuery.isLoading ? (
                <Skeleton className="h-7 w-12" />
              ) : (
                (docs?.total ?? 0)
              )}
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-2 text-xs text-slate-500 dark:text-slate-400">
            {isAuthenticated
              ? `Ready: ${statusCounts.ready} · Processing: ${statusCounts.processing + statusCounts.uploaded} · Failed: ${statusCounts.failed}`
              : "Connect a workspace to view document counts."}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription className="flex items-center gap-1.5">
              <Activity className="h-3.5 w-3.5" />
              Session Expiry
            </CardDescription>
            <CardTitle className="text-sm font-medium">
              {session?.authenticated ? formatDateTime(session.expires_at) : "No active session"}
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-2 text-xs text-slate-500 dark:text-slate-400">
            HttpOnly server-side session cookie.
          </CardContent>
        </Card>
      </div>

      {/* Document Inventory or Connection Prompt */}
      <Card>
        <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle>Recent Workspace Documents</CardTitle>
            <CardDescription>
              Authorized metadata returned from <span className="font-mono">GET /documents</span>.
            </CardDescription>
          </div>
          <Link href="/documents">
            <Button variant="secondary" size="sm">
              <span>Open Document Library</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </Link>
        </CardHeader>
        <CardContent>
          {!isAuthenticated ? (
            <EmptyState
              icon={<KeyRound className="h-5 w-5" />}
              title="No workspace session connected"
              description="Connect using a scoped workspace API key to inspect your documents and prepare grounded question answering."
              action={
                <Link href="/connect">
                  <Button size="sm">Connect Workspace</Button>
                </Link>
              }
            />
          ) : documentsQuery.isLoading ? (
            <div className="space-y-2">
              <Skeleton className="h-8 w-full" />
              <Skeleton className="h-8 w-full" />
              <Skeleton className="h-8 w-full" />
            </div>
          ) : documentsQuery.isError ? (
            <ErrorState
              title="Failed to load documents"
              message={
                documentsQuery.error instanceof BffClientError
                  ? documentsQuery.error.message
                  : "Unable to retrieve workspace documents."
              }
              requestId={
                documentsQuery.error instanceof BffClientError
                  ? documentsQuery.error.requestId
                  : null
              }
              onRetry={() => void documentsQuery.refetch()}
            />
          ) : !docs || docs.items.length === 0 ? (
            <EmptyState
              icon={<FileText className="h-5 w-5" />}
              title="This workspace has no documents yet"
              description="Upload a PDF, Markdown, or plain text file to begin durable ingestion."
              action={
                <Button size="sm" onClick={() => setUploadOpen(true)}>
                  <Upload className="h-3.5 w-3.5" />
                  <span>Upload Document</span>
                </Button>
              }
            />
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Filename</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Type</TableHead>
                  <TableHead>Size</TableHead>
                  <TableHead>Updated</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {docs.items.map((doc) => (
                  <TableRow key={doc.id}>
                    <TableCell className="font-medium text-slate-900 dark:text-slate-100">
                      {doc.original_filename}
                    </TableCell>
                    <TableCell>
                      <StatusBadge tone={statusTone(doc.status)}>{doc.status}</StatusBadge>
                    </TableCell>
                    <TableCell className="font-mono text-[11px]">{doc.content_type}</TableCell>
                    <TableCell>{formatBytes(doc.size_bytes)}</TableCell>
                    <TableCell>{formatDateTime(doc.updated_at)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      {/* Upcoming Stage Navigation */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FileText className="h-4 w-4 text-[#1e3a5f] dark:text-blue-400" />
              Document &amp; Ingestion Workflow
            </CardTitle>
            <CardDescription>
              Upload PDF, Markdown, or text documents and monitor durable PostgreSQL ingestion jobs.
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-wrap gap-2">
            <Link href="/documents">
              <Button variant="secondary" size="sm">
                Open Document Library
              </Button>
            </Link>
            <Link href="/ingestion">
              <Button variant="ghost" size="sm">
                Ingestion Status
              </Button>
            </Link>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <MessageSquareText className="h-4 w-4 text-[#1e3a5f] dark:text-blue-400" />
              Evidence-Grounded QA
            </CardTitle>
            <CardDescription>
              Ask synchronous questions with hybrid retrieval, 1-based citations, and explicit abstention states.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Link href="/ask">
              <Button variant="secondary" size="sm">
                Open Ask EvidenceDesk
              </Button>
            </Link>
          </CardContent>
        </Card>
      </div>
      <UploadDialog open={uploadOpen} onClose={() => setUploadOpen(false)} />
    </div>
  );
}
