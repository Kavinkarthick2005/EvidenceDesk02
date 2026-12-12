"use client";

import * as React from "react";
import Link from "next/link";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  FileText,
  KeyRound,
  Play,
  Search,
  Trash2,
  Upload,
} from "lucide-react";
import {
  BffClientError,
  fetchBffDocuments,
  fetchBffSession,
  triggerBffIngestion,
} from "@/lib/api/bff-client";
import { formatBytes, formatDateTime } from "@/lib/utils";
import type { DocumentResponse, DocumentStatus } from "@/types/api";
import { StatusBadge, type BadgeTone } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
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
import { UploadDialog } from "@/features/documents/UploadDialog";
import { DeleteDocumentDialog } from "@/features/documents/DeleteDocumentDialog";

const PAGE_SIZE = 20;

function documentStatusTone(status: DocumentStatus): BadgeTone {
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

export function DocumentsView() {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();

  const [skip, setSkip] = React.useState(0);
  const [statusFilter, setStatusFilter] = React.useState<DocumentStatus | "">("");
  const [pageSearch, setPageSearch] = React.useState("");
  const [uploadOpen, setUploadOpen] = React.useState(false);
  const [deleteTarget, setDeleteTarget] = React.useState<DocumentResponse | null>(null);
  const [enqueuingId, setEnqueuingId] = React.useState<string | null>(null);

  const sessionQuery = useQuery({
    queryKey: ["session"],
    queryFn: fetchBffSession,
  });

  const isAuthenticated = Boolean(sessionQuery.data?.authenticated);
  const workspaceId = sessionQuery.data?.workspace?.id ?? "none";

  const docsQuery = useQuery({
    queryKey: ["documents", workspaceId, skip, PAGE_SIZE, statusFilter],
    queryFn: () => fetchBffDocuments(skip, PAGE_SIZE, statusFilter),
    enabled: isAuthenticated,
  });

  const handleTriggerIngest = async (doc: DocumentResponse) => {
    if (enqueuingId) {
      return;
    }
    setEnqueuingId(doc.id);
    try {
      await triggerBffIngestion(doc.id);
      await queryClient.invalidateQueries({ queryKey: ["documents"] });
      await queryClient.invalidateQueries({ queryKey: ["ingestion"] });
      pushToast({
        title: "Ingestion enqueued",
        description: `Durable job requested for "${doc.original_filename}".`,
        tone: "success",
      });
    } catch (err) {
      pushToast({
        title: "Ingestion request failed",
        description:
          err instanceof BffClientError ? err.message : "Unable to enqueue document ingestion.",
        tone: "error",
      });
    } finally {
      setEnqueuingId(null);
    }
  };

  const items = docsQuery.data?.items ?? [];
  const total = docsQuery.data?.total ?? 0;
  const normalizedSearch = pageSearch.trim().toLowerCase();
  const filteredItems = normalizedSearch
    ? items.filter((doc) => doc.original_filename.toLowerCase().includes(normalizedSearch))
    : items;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Document Library
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Upload, inspect, trigger durable ingestion, or remove workspace documents.
          </p>
        </div>
        {isAuthenticated ? (
          <div className="flex items-center gap-2">
            <Link href="/ingestion">
              <Button variant="secondary" size="sm">
                <Activity className="h-3.5 w-3.5" />
                <span>Ingestion Status</span>
              </Button>
            </Link>
            <Button size="sm" onClick={() => setUploadOpen(true)}>
              <Upload className="h-3.5 w-3.5" />
              <span>Upload Document</span>
            </Button>
          </div>
        ) : null}
      </div>

      {!isAuthenticated ? (
        <EmptyState
          icon={<KeyRound className="h-5 w-5" />}
          title="Connect a workspace to manage documents"
          description="Authenticate with a scoped workspace API key to upload or inspect documents."
          action={
            <Link href="/connect">
              <Button size="sm">Connect Workspace</Button>
            </Link>
          }
        />
      ) : (
        <Card>
          <CardHeader className="gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle>
                Workspace Documents ({total})
              </CardTitle>
              <CardDescription>
                Server-paginated results ({items.length} loaded on this page
                {normalizedSearch ? `, ${filteredItems.length} matching page filter` : ""}).
              </CardDescription>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="relative w-full sm:w-56">
                <Search className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 text-slate-400" />
                <Input
                  aria-label="Filter loaded page by filename"
                  placeholder="Filter loaded page..."
                  value={pageSearch}
                  onChange={(e) => setPageSearch(e.target.value)}
                  className="pl-8 text-xs"
                />
              </div>

              <select
                aria-label="Filter by document status"
                value={statusFilter}
                onChange={(e) => {
                  setSkip(0);
                  setStatusFilter(e.target.value as DocumentStatus | "");
                }}
                className="h-9 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-800 focus-visible:outline-2 focus-visible:outline-[#1e3a5f] dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
              >
                <option value="">All statuses</option>
                <option value="uploaded">Uploaded</option>
                <option value="processing">Processing</option>
                <option value="ready">Ready</option>
                <option value="failed">Failed</option>
              </select>
            </div>
          </CardHeader>

          <CardContent>
            {docsQuery.isLoading ? (
              <div className="space-y-2">
                <Skeleton className="h-9 w-full" />
                <Skeleton className="h-9 w-full" />
                <Skeleton className="h-9 w-full" />
              </div>
            ) : docsQuery.isError ? (
              <ErrorState
                title="Unable to load documents"
                message={
                  docsQuery.error instanceof BffClientError
                    ? docsQuery.error.message
                    : "Failed to fetch workspace documents."
                }
                requestId={
                  docsQuery.error instanceof BffClientError ? docsQuery.error.requestId : null
                }
                onRetry={() => void docsQuery.refetch()}
              />
            ) : filteredItems.length === 0 ? (
              <EmptyState
                icon={<FileText className="h-5 w-5" />}
                title={
                  total === 0
                    ? "No documents in this workspace"
                    : "No matching documents on this page"
                }
                description={
                  total === 0
                    ? "Upload a PDF, Markdown, or plain text file to begin durable ingestion."
                    : "Adjust your current-page filename filter or status filter."
                }
                action={
                  total === 0 ? (
                    <Button size="sm" onClick={() => setUploadOpen(true)}>
                      <Upload className="h-3.5 w-3.5" />
                      <span>Upload Document</span>
                    </Button>
                  ) : undefined
                }
              />
            ) : (
              <>
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Filename</TableHead>
                      <TableHead>Status</TableHead>
                      <TableHead>Type</TableHead>
                      <TableHead>Size</TableHead>
                      <TableHead>Updated</TableHead>
                      <TableHead className="text-right">Actions</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {filteredItems.map((doc) => (
                      <TableRow key={doc.id}>
                        <TableCell className="max-w-[240px] truncate font-medium text-slate-900 dark:text-slate-100">
                          {doc.original_filename}
                        </TableCell>
                        <TableCell>
                          <StatusBadge tone={documentStatusTone(doc.status)}>
                            {doc.status}
                          </StatusBadge>
                        </TableCell>
                        <TableCell className="font-mono text-[11px]">{doc.content_type}</TableCell>
                        <TableCell>{formatBytes(doc.size_bytes)}</TableCell>
                        <TableCell>{formatDateTime(doc.updated_at)}</TableCell>
                        <TableCell className="text-right">
                          <div className="inline-flex items-center justify-end gap-1.5">
                            {doc.status === "uploaded" || doc.status === "failed" ? (
                              <Button
                                variant="secondary"
                                size="sm"
                                disabled={enqueuingId === doc.id}
                                onClick={() => void handleTriggerIngest(doc)}
                              >
                                <Play className="h-3 w-3" />
                                <span>{enqueuingId === doc.id ? "Queuing..." : "Ingest"}</span>
                              </Button>
                            ) : null}
                            <Button
                              variant="ghost"
                              size="sm"
                              aria-label={`Delete ${doc.original_filename}`}
                              onClick={() => setDeleteTarget(doc)}
                            >
                              <Trash2 className="h-3.5 w-3.5 text-red-600 dark:text-red-400" />
                              <span className="sr-only sm:not-sr-only">Delete</span>
                            </Button>
                          </div>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>

                {total > PAGE_SIZE ? (
                  <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-600 dark:border-slate-800 dark:text-slate-400">
                    <span>
                      Showing {skip + 1}–{Math.min(skip + items.length, total)} of {total}
                    </span>
                    <div className="flex items-center gap-2">
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={skip === 0}
                        onClick={() => setSkip((prev) => Math.max(0, prev - PAGE_SIZE))}
                      >
                        <ChevronLeft className="h-3.5 w-3.5" />
                        <span>Previous</span>
                      </Button>
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={skip + PAGE_SIZE >= total}
                        onClick={() => setSkip((prev) => prev + PAGE_SIZE)}
                      >
                        <span>Next</span>
                        <ChevronRight className="h-3.5 w-3.5" />
                      </Button>
                    </div>
                  </div>
                ) : null}
              </>
            )}
          </CardContent>
        </Card>
      )}

      <UploadDialog open={uploadOpen} onClose={() => setUploadOpen(false)} />
      <DeleteDocumentDialog document={deleteTarget} onClose={() => setDeleteTarget(null)} />
    </div>
  );
}
