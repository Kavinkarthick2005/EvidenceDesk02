"use client";

import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, ShieldAlert } from "lucide-react";
import { BffClientError, fetchBffAuditLogs } from "@/lib/api/bff-client";
import { formatDateTime } from "@/lib/utils";
import { StatusBadge } from "@/components/ui/badge";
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

const PAGE_SIZE = 20;

export function AuditLogsTab({ workspaceId }: { workspaceId: string }) {
  const [skip, setSkip] = React.useState(0);
  const [outcomeFilter, setOutcomeFilter] = React.useState("");

  const auditQuery = useQuery({
    queryKey: ["settings", "audit-logs", workspaceId, skip, outcomeFilter],
    queryFn: () =>
      fetchBffAuditLogs({
        workspaceId,
        skip,
        limit: PAGE_SIZE,
        outcome: outcomeFilter || undefined,
      }),
  });

  const items = auditQuery.data?.items ?? [];
  const total = auditQuery.data?.total ?? 0;

  return (
    <Card>
      <CardHeader className="gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <CardTitle>Read-Only Workspace Audit Logs ({total})</CardTitle>
          <CardDescription>
            PostgreSQL SQL triggers restrict the runtime role from mutating or deleting audit rows (database owners/administrators retain elevated authority).
          </CardDescription>
        </div>

        <select
          aria-label="Filter audit logs by outcome"
          value={outcomeFilter}
          onChange={(e) => {
            setSkip(0);
            setOutcomeFilter(e.target.value);
          }}
          className="h-9 rounded-md border border-slate-300 bg-white px-2.5 text-xs dark:border-slate-700 dark:bg-slate-950"
        >
          <option value="">All outcomes</option>
          <option value="success">success</option>
          <option value="denied">denied</option>
        </select>
      </CardHeader>

      <CardContent>
        {auditQuery.isLoading ? (
          <div className="space-y-2">
            <Skeleton className="h-9 w-full" />
            <Skeleton className="h-9 w-full" />
          </div>
        ) : auditQuery.isError ? (
          <ErrorState
            title="Unable to load audit logs"
            message={
              auditQuery.error instanceof BffClientError
                ? auditQuery.error.message
                : "Failed to retrieve workspace audit logs."
            }
            requestId={
              auditQuery.error instanceof BffClientError ? auditQuery.error.requestId : null
            }
            onRetry={() => void auditQuery.refetch()}
          />
        ) : items.length === 0 ? (
          <EmptyState
            icon={<ShieldAlert className="h-5 w-5" />}
            title="No audit events found"
            description="No audit log entries match the selected filter."
          />
        ) : (
          <>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Time</TableHead>
                  <TableHead>Action</TableHead>
                  <TableHead>Outcome</TableHead>
                  <TableHead>Actor / Target</TableHead>
                  <TableHead>Details</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {items.map((log) => (
                  <TableRow key={log.id}>
                    <TableCell className="whitespace-nowrap">
                      {formatDateTime(log.created_at)}
                    </TableCell>
                    <TableCell className="font-mono text-[11px]">{log.action}</TableCell>
                    <TableCell>
                      <StatusBadge tone={log.outcome === "success" ? "success" : "danger"}>
                        {log.outcome}
                      </StatusBadge>
                    </TableCell>
                    <TableCell className="font-mono text-[10px] text-slate-600 dark:text-slate-400">
                      <div>Actor: {log.actor_user_id ? `${log.actor_user_id.slice(0, 8)}…` : "—"}</div>
                      <div>
                        Target: {log.target_type} {log.target_id ? `${log.target_id.slice(0, 8)}…` : ""}
                      </div>
                      {log.request_id ? <div>Req: {log.request_id.slice(0, 8)}…</div> : null}
                    </TableCell>
                    <TableCell className="max-w-[260px]">
                      <pre className="overflow-x-auto whitespace-pre-wrap break-words font-mono text-[10px] text-slate-700 dark:text-slate-300">
                        {JSON.stringify(log.details ?? {})}
                      </pre>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>

            {total > PAGE_SIZE ? (
              <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-xs dark:border-slate-800">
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
  );
}
