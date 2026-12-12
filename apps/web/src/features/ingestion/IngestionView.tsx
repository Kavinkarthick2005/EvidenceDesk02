"use client";

import * as React from "react";
import Link from "next/link";
import { useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, KeyRound, RefreshCw, RotateCcw } from "lucide-react";
import {
  BffClientError,
  fetchBffDocuments,
  fetchBffIngestionStatus,
  fetchBffSession,
  triggerBffIngestion,
} from "@/lib/api/bff-client";
import { formatDateTime } from "@/lib/utils";
import type {
  DocumentIngestionStatusResponse,
  DocumentResponse,
  DocumentStatus,
  IngestionJobStatus,
} from "@/types/api";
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
import { useToast } from "@/components/ui/toast";

const ACTIVE_POLL_INTERVAL_MS = 1500;
const INGESTION_PAGE_LIMIT = 20;

function isJobActive(status: IngestionJobStatus | undefined): boolean {
  return status === "queued" || status === "running" || status === "retry_wait";
}

function isDocActive(status: DocumentStatus): boolean {
  return status === "uploaded" || status === "processing";
}

function jobTone(status: IngestionJobStatus): BadgeTone {
  switch (status) {
    case "succeeded":
      return "success";
    case "queued":
    case "running":
    case "retry_wait":
      return "warning";
    case "failed":
    case "cancelled":
      return "danger";
    default:
      return "neutral";
  }
}

function docTone(status: DocumentStatus): BadgeTone {
  switch (status) {
    case "ready":
      return "success";
    case "uploaded":
    case "processing":
      return "warning";
    case "failed":
      return "danger";
    default:
      return "neutral";
  }
}

export function IngestionView() {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const [retryingId, setRetryingId] = React.useState<string | null>(null);

  const sessionQuery = useQuery({
    queryKey: ["session"],
    queryFn: fetchBffSession,
  });

  const isAuthenticated = Boolean(sessionQuery.data?.authenticated);
  const workspaceId = sessionQuery.data?.workspace?.id ?? "none";

  const docsQuery = useQuery({
    queryKey: ["documents", workspaceId, 0, INGESTION_PAGE_LIMIT, ""],
    queryFn: () => fetchBffDocuments(0, INGESTION_PAGE_LIMIT, ""),
    enabled: isAuthenticated,
    refetchIntervalInBackground: false,
    refetchInterval: (query) => {
      if (!isAuthenticated) {
        return false;
      }
      const items = query.state.data?.items ?? [];
      return items.some((d) => isDocActive(d.status)) ? ACTIVE_POLL_INTERVAL_MS : false;
    },
  });

  const docs: DocumentResponse[] = docsQuery.data?.items ?? [];

  const statusQueries = useQueries({
    queries: docs.map((doc) => ({
      queryKey: ["ingestion", workspaceId, doc.id] as const,
      queryFn: () => fetchBffIngestionStatus(doc.id),
      enabled: isAuthenticated,
      refetchIntervalInBackground: false,
      refetchInterval: (query: {
        state: {
          data?: DocumentIngestionStatusResponse;
          error?: unknown;
          fetchFailureCount: number;
        };
      }) => {
        if (!isAuthenticated) {
          return false;
        }
        const err = query.state.error;
        if (err instanceof BffClientError && err.retryAfter) {
          const sec = Number.parseInt(err.retryAfter, 10);
          if (Number.isFinite(sec) && sec > 0) {
            return sec * 1000;
          }
        }
        if (query.state.fetchFailureCount > 0) {
          return Math.min(30_000, ACTIVE_POLL_INTERVAL_MS * 2 ** query.state.fetchFailureCount);
        }
        const data = query.state.data;
        if (!data) {
          return isDocActive(doc.status) ? ACTIVE_POLL_INTERVAL_MS : false;
        }
        if (isJobActive(data.job?.status) || isDocActive(data.document_status)) {
          return ACTIVE_POLL_INTERVAL_MS;
        }
        return false;
      },
    })),
  });

  const handleRetry = async (doc: DocumentResponse) => {
    if (retryingId) {
      return;
    }
    setRetryingId(doc.id);
    try {
      await triggerBffIngestion(doc.id);
      await queryClient.invalidateQueries({ queryKey: ["documents"] });
      await queryClient.invalidateQueries({ queryKey: ["ingestion", workspaceId, doc.id] });
      pushToast({
        title: "Re-ingestion requested",
        description: `Durable job enqueued for "${doc.original_filename}".`,
        tone: "success",
      });
    } catch (err) {
      pushToast({
        title: "Retry failed",
        description: err instanceof BffClientError ? err.message : "Unable to retry ingestion.",
        tone: "error",
      });
    } finally {
      setRetryingId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Durable Ingestion Status
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Per-document PostgreSQL job tracking. Active jobs poll every 1.5s while visible; terminal states stop automatically.
          </p>
        </div>
        {isAuthenticated ? (
          <Button
            variant="secondary"
            size="sm"
            onClick={() => {
              void docsQuery.refetch();
              void queryClient.invalidateQueries({ queryKey: ["ingestion"] });
            }}
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>Refresh</span>
          </Button>
        ) : null}
      </div>

      {!isAuthenticated ? (
        <EmptyState
          icon={<KeyRound className="h-5 w-5" />}
          title="Connect a workspace to view ingestion status"
          description="Authenticate with a scoped workspace API key to inspect durable ingestion jobs."
          action={
            <Link href="/connect">
              <Button size="sm">Connect Workspace</Button>
            </Link>
          }
        />
      ) : docsQuery.isLoading ? (
        <Card>
          <CardContent className="space-y-2 py-6">
            <Skeleton className="h-9 w-full" />
            <Skeleton className="h-9 w-full" />
          </CardContent>
        </Card>
      ) : docsQuery.isError ? (
        <ErrorState
          title="Failed to load ingestion view"
          message={
            docsQuery.error instanceof BffClientError
              ? docsQuery.error.message
              : "Unable to load workspace documents."
          }
          requestId={docsQuery.error instanceof BffClientError ? docsQuery.error.requestId : null}
          onRetry={() => void docsQuery.refetch()}
        />
      ) : docs.length === 0 ? (
        <EmptyState
          icon={<Activity className="h-5 w-5" />}
          title="No documents to monitor"
          description="Upload a document from the Document Library to observe its durable ingestion lifecycle."
          action={
            <Link href="/documents">
              <Button size="sm">Go to Document Library</Button>
            </Link>
          }
        />
      ) : (
        <Card>
          <CardHeader>
            <CardTitle>Ingestion Jobs (Latest {docs.length} Documents)</CardTitle>
            <CardDescription>
              Distinguishes Document Status, Job Status, automatic retries (attempt count / next run), and user-requested re-ingestion.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Document</TableHead>
                  <TableHead>Document Status</TableHead>
                  <TableHead>Job Status</TableHead>
                  <TableHead>Attempts</TableHead>
                  <TableHead>Schedule / Error</TableHead>
                  <TableHead className="text-right">Action</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {docs.map((doc, idx) => {
                  const statusQuery = statusQueries[idx];
                  const detail = statusQuery?.data;
                  const job = detail?.job ?? null;
                  const effectiveDocStatus = detail?.document_status ?? doc.status;
                  const canRetry =
                    !isJobActive(job?.status) &&
                    (effectiveDocStatus === "failed" ||
                      effectiveDocStatus === "uploaded" ||
                      job?.status === "cancelled");

                  return (
                    <TableRow key={doc.id}>
                      <TableCell className="max-w-[200px] truncate font-medium text-slate-900 dark:text-slate-100">
                        {doc.original_filename}
                      </TableCell>
                      <TableCell>
                        <StatusBadge tone={docTone(effectiveDocStatus)}>
                          {effectiveDocStatus}
                        </StatusBadge>
                      </TableCell>
                      <TableCell>
                        {statusQuery?.isLoading ? (
                          <Skeleton className="h-5 w-20" />
                        ) : job ? (
                          <StatusBadge tone={jobTone(job.status)}>{job.status}</StatusBadge>
                        ) : (
                          <StatusBadge tone="neutral">none</StatusBadge>
                        )}
                      </TableCell>
                      <TableCell className="font-mono text-[11px]">
                        {job ? `${job.attempt_count} / ${job.max_attempts}` : "—"}
                      </TableCell>
                      <TableCell className="text-[11px] text-slate-600 dark:text-slate-400">
                        {job?.error_code ? (
                          <span className="font-mono text-red-700 dark:text-red-400">
                            {job.error_code}
                          </span>
                        ) : job?.status === "retry_wait" ? (
                          <span>Auto-retry at {formatDateTime(job.next_run_at)}</span>
                        ) : job?.completed_at ? (
                          <span>Completed {formatDateTime(job.completed_at)}</span>
                        ) : job?.started_at ? (
                          <span>Started {formatDateTime(job.started_at)}</span>
                        ) : (
                          "—"
                        )}
                      </TableCell>
                      <TableCell className="text-right">
                        {canRetry ? (
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={retryingId === doc.id}
                            onClick={() => void handleRetry(doc)}
                          >
                            <RotateCcw className="h-3 w-3" />
                            <span>{retryingId === doc.id ? "Queuing..." : "Retry"}</span>
                          </Button>
                        ) : (
                          <span className="text-[11px] text-slate-400">—</span>
                        )}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
