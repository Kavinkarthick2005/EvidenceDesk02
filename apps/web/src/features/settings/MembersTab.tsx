"use client";

import * as React from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { UserPlus, Users, Trash2 } from "lucide-react";
import {
  addBffMember,
  BffClientError,
  fetchBffMembers,
  revokeBffMember,
  updateBffMember,
} from "@/lib/api/bff-client";
import { formatDateTime } from "@/lib/utils";
import type { WorkspaceMemberResponse, WorkspaceRole } from "@/types/api";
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

export function MembersTab({ workspaceId }: { workspaceId: string }) {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();

  const [newUserId, setNewUserId] = React.useState("");
  const [newRole, setNewRole] = React.useState<WorkspaceRole>("member");
  const [adding, setAdding] = React.useState(false);
  const [updatingUserId, setUpdatingUserId] = React.useState<string | null>(null);
  const [revokeTarget, setRevokeTarget] = React.useState<WorkspaceMemberResponse | null>(null);
  const [revoking, setRevoking] = React.useState(false);
  const [mutationError, setMutationError] = React.useState<{
    message: string;
    requestId?: string | null;
  } | null>(null);

  const membersQuery = useQuery({
    queryKey: ["settings", "members", workspaceId],
    queryFn: () => fetchBffMembers(workspaceId, 0, 50),
  });

  const handleAddMember = async (e: React.FormEvent) => {
    e.preventDefault();
    if (adding) {
      return;
    }
    setMutationError(null);
    setAdding(true);
    try {
      await addBffMember(workspaceId, {
        user_id: newUserId.trim(),
        role: newRole,
      });
      setNewUserId("");
      await queryClient.invalidateQueries({ queryKey: ["settings", "members", workspaceId] });
      pushToast({
        title: "Member added",
        description: `User assigned role "${newRole}".`,
        tone: "success",
      });
    } catch (err) {
      setMutationError(
        err instanceof BffClientError
          ? { message: err.message, requestId: err.requestId }
          : { message: "Unable to add workspace member." }
      );
    } finally {
      setAdding(false);
    }
  };

  const handleRoleChange = async (member: WorkspaceMemberResponse, role: WorkspaceRole) => {
    if (updatingUserId || member.role === role) {
      return;
    }
    setMutationError(null);
    setUpdatingUserId(member.user_id);
    try {
      await updateBffMember(workspaceId, member.user_id, { role });
      await queryClient.invalidateQueries({ queryKey: ["settings", "members", workspaceId] });
      pushToast({
        title: "Role updated",
        description: `Updated member role to "${role}".`,
        tone: "success",
      });
    } catch (err) {
      setMutationError(
        err instanceof BffClientError
          ? { message: err.message, requestId: err.requestId }
          : { message: "Unable to update member role." }
      );
    } finally {
      setUpdatingUserId(null);
    }
  };

  const handleRevoke = async () => {
    if (!revokeTarget || revoking) {
      return;
    }
    setRevoking(true);
    setMutationError(null);
    try {
      await revokeBffMember(workspaceId, revokeTarget.user_id);
      await queryClient.invalidateQueries({ queryKey: ["settings", "members", workspaceId] });
      await queryClient.invalidateQueries({ queryKey: ["settings", "api-keys", workspaceId] });
      pushToast({
        title: "Membership revoked",
        description: "Member deactivated and workspace API keys revoked.",
        tone: "info",
      });
      setRevokeTarget(null);
    } catch (err) {
      setMutationError(
        err instanceof BffClientError
          ? { message: err.message, requestId: err.requestId }
          : { message: "Unable to revoke membership." }
      );
    } finally {
      setRevoking(false);
    }
  };

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <UserPlus className="h-4 w-4 text-[#1e3a5f] dark:text-blue-400" />
            <span>Add Existing User</span>
          </CardTitle>
          <CardDescription>
            Requires an existing provisioned user UUID (no email lookup or external invite flow). Backend enforces role hierarchy.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleAddMember} className="flex flex-wrap items-end gap-3">
            <div className="min-w-[240px] flex-1 space-y-1">
              <label htmlFor="member-user-id" className="block text-xs font-medium">
                User UUID
              </label>
              <Input
                id="member-user-id"
                placeholder="xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
                value={newUserId}
                onChange={(e) => setNewUserId(e.target.value)}
                disabled={adding}
                required
              />
            </div>

            <div className="w-36 space-y-1">
              <label htmlFor="member-role-select" className="block text-xs font-medium">
                Role
              </label>
              <select
                id="member-role-select"
                value={newRole}
                disabled={adding}
                onChange={(e) => setNewRole(e.target.value as WorkspaceRole)}
                className="h-9 w-full rounded-md border border-slate-300 bg-white px-2.5 text-xs dark:border-slate-700 dark:bg-slate-950"
              >
                <option value="viewer">viewer</option>
                <option value="member">member</option>
                <option value="admin">admin</option>
                <option value="owner">owner</option>
              </select>
            </div>

            <Button type="submit" size="sm" disabled={adding || !newUserId.trim()}>
              {adding ? "Adding..." : "Add Member"}
            </Button>
          </form>
        </CardContent>
      </Card>

      {mutationError ? (
        <ErrorState
          title="Membership operation failed"
          message={mutationError.message}
          requestId={mutationError.requestId}
        />
      ) : null}

      <Card>
        <CardHeader>
          <CardTitle>Workspace Members ({membersQuery.data?.total ?? 0})</CardTitle>
          <CardDescription>
            User emails are intentionally omitted across tenant boundaries; identities are shown by User UUID.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {membersQuery.isLoading ? (
            <div className="space-y-2">
              <Skeleton className="h-8 w-full" />
              <Skeleton className="h-8 w-full" />
            </div>
          ) : membersQuery.isError ? (
            <ErrorState
              title="Unable to load members"
              message={
                membersQuery.error instanceof BffClientError
                  ? membersQuery.error.message
                  : "Failed to list workspace members."
              }
              requestId={
                membersQuery.error instanceof BffClientError
                  ? membersQuery.error.requestId
                  : null
              }
              onRetry={() => void membersQuery.refetch()}
            />
          ) : !membersQuery.data || membersQuery.data.items.length === 0 ? (
            <EmptyState
              icon={<Users className="h-5 w-5" />}
              title="No members found"
              description="No memberships were returned for this workspace."
            />
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>User UUID</TableHead>
                  <TableHead>Role</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Updated</TableHead>
                  <TableHead className="text-right">Actions</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {membersQuery.data.items.map((m) => (
                  <TableRow key={m.id}>
                    <TableCell className="font-mono text-[11px]">{m.user_id}</TableCell>
                    <TableCell>
                      <select
                        aria-label={`Role for user ${m.user_id}`}
                        value={m.role}
                        disabled={!m.is_active || updatingUserId === m.user_id}
                        onChange={(e) => void handleRoleChange(m, e.target.value as WorkspaceRole)}
                        className="h-8 rounded border border-slate-300 bg-white px-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                      >
                        <option value="viewer">viewer</option>
                        <option value="member">member</option>
                        <option value="admin">admin</option>
                        <option value="owner">owner</option>
                      </select>
                    </TableCell>
                    <TableCell>
                      <StatusBadge tone={m.is_active ? "success" : "danger"}>
                        {m.is_active ? "Active" : "Revoked"}
                      </StatusBadge>
                    </TableCell>
                    <TableCell>{formatDateTime(m.updated_at)}</TableCell>
                    <TableCell className="text-right">
                      {m.is_active ? (
                        <Button
                          variant="ghost"
                          size="sm"
                          aria-label={`Revoke membership for ${m.user_id}`}
                          onClick={() => setRevokeTarget(m)}
                        >
                          <Trash2 className="h-3.5 w-3.5 text-red-600" />
                          <span>Revoke</span>
                        </Button>
                      ) : (
                        <span className="text-[11px] text-slate-400">—</span>
                      )}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      <Dialog
        open={Boolean(revokeTarget)}
        onClose={() => {
          if (!revoking) {
            setRevokeTarget(null);
          }
        }}
        title="Revoke Workspace Membership"
        description="Soft-revoking membership disables workspace access and revokes all API keys held by this user in this workspace."
      >
        <div className="space-y-4 text-xs">
          {revokeTarget ? (
            <p className="font-mono text-slate-700 dark:text-slate-300">
              User: {revokeTarget.user_id} ({revokeTarget.role})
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
      </Dialog>
    </div>
  );
}
