"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  FileText,
  KeyRound,
  LayoutDashboard,
  LogOut,
  Menu,
  MessageSquareText,
  Moon,
  Settings,
  ShieldCheck,
  Sun,
  X,
} from "lucide-react";
import {
  disconnectBffSession,
  fetchBffHealth,
  fetchBffSession,
} from "@/lib/api/bff-client";
import { cn } from "@/lib/utils";
import { useTheme } from "@/components/providers";
import { useEvidenceInspector } from "@/components/layout/InspectorContext";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/ui/badge";
import { useToast } from "@/components/ui/toast";

interface NavItem {
  href: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  stageLabel?: string;
}

const NAV_ITEMS: NavItem[] = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/documents", label: "Documents", icon: FileText },
  { href: "/ask", label: "Ask EvidenceDesk", icon: MessageSquareText },
  { href: "/ingestion", label: "Ingestion", icon: Activity },
  { href: "/settings", label: "Workspace Settings", icon: Settings },
];

export interface AppShellProps {
  children: React.ReactNode;
  inspector?: React.ReactNode;
}

export function AppShell({ children, inspector }: AppShellProps) {
  const pathname = usePathname();
  const router = useRouter();
  const queryClient = useQueryClient();
  const { theme, toggleTheme } = useTheme();
  const { inspectorNode, setInspectorNode } = useEvidenceInspector();
  const { pushToast } = useToast();
  const [mobileNavOpen, setMobileNavOpen] = React.useState(false);
  const [loggingOut, setLoggingOut] = React.useState(false);

  const sessionQuery = useQuery({
    queryKey: ["session"],
    queryFn: fetchBffSession,
  });

  const clearClientAuthCaches = React.useCallback(() => {
    setInspectorNode(null);
    queryClient.setQueryData(["session"], {
      authenticated: false,
      workspace: null,
      workspaces: [],
      expires_at: null,
      key_prefix: null,
    });
    queryClient.removeQueries({ queryKey: ["documents"] });
    queryClient.removeQueries({ queryKey: ["ingestion"] });
    queryClient.removeQueries({ queryKey: ["settings"] });
  }, [queryClient, setInspectorNode]);

  // Cross-tab logout listener
  React.useEffect(() => {
    if (typeof BroadcastChannel === "undefined") {
      return;
    }
    const channel = new BroadcastChannel("evidencedesk_auth");
    channel.onmessage = (evt) => {
      if (evt.data === "logout") {
        clearClientAuthCaches();
      }
    };
    return () => channel.close();
  }, [clearClientAuthCaches]);

  // Automatic session-expiry cleanup without requiring a new API request
  React.useEffect(() => {
    const expiresAt = sessionQuery.data?.expires_at;
    if (!sessionQuery.data?.authenticated || !expiresAt) {
      return;
    }
    const msRemaining = new Date(expiresAt).getTime() - Date.now();
    if (msRemaining <= 0) {
      clearClientAuthCaches();
      return;
    }
    const timer = window.setTimeout(() => {
      clearClientAuthCaches();
      pushToast({
        title: "Session expired",
        description: "Your workspace session expired. Reconnect to continue.",
        tone: "info",
      });
    }, msRemaining);
    return () => window.clearTimeout(timer);
  }, [sessionQuery.data?.authenticated, sessionQuery.data?.expires_at, clearClientAuthCaches, pushToast]);

  const healthQuery = useQuery({
    queryKey: ["backend-health"],
    queryFn: fetchBffHealth,
    refetchInterval: 30_000,
  });

  const handleLogout = async () => {
    setLoggingOut(true);
    try {
      await disconnectBffSession();
      clearClientAuthCaches();
      if (typeof BroadcastChannel !== "undefined") {
        const channel = new BroadcastChannel("evidencedesk_auth");
        channel.postMessage("logout");
        channel.close();
      }
      await queryClient.invalidateQueries({ queryKey: ["session"] });
      pushToast({
        title: "Session cleared",
        description: "Workspace credentials were removed from the server session.",
        tone: "info",
      });
      router.push("/connect");
    } catch {
      pushToast({
        title: "Logout failed",
        description: "Unable to clear the active session.",
        tone: "error",
      });
    } finally {
      setLoggingOut(false);
    }
  };

  const session = sessionQuery.data;
  const health = healthQuery.data;
  const isReady = Boolean(health?.reachable && health?.readiness_status_code === 200);

  const renderNavLinks = (onNavigate?: () => void) => (
    <nav aria-label="Primary navigation" className="flex flex-col gap-1 px-3 py-4">
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        const active = pathname === item.href;
        return (
          <Link
            key={item.href}
            href={item.href}
            onClick={onNavigate}
            aria-current={active ? "page" : undefined}
            className={cn(
              "flex items-center justify-between rounded-md px-3 py-2 text-sm font-medium transition-colors",
              "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1e3a5f] dark:focus-visible:outline-blue-400",
              active
                ? "bg-[#1e3a5f] text-white dark:bg-blue-600"
                : "text-slate-700 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800/80"
            )}
          >
            <span className="flex items-center gap-2.5">
              <Icon className="h-4 w-4 shrink-0" />
              <span>{item.label}</span>
            </span>
            {item.stageLabel ? (
              <span
                className={cn(
                  "rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide",
                  active
                    ? "bg-white/20 text-white"
                    : "bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-400"
                )}
              >
                {item.stageLabel}
              </span>
            ) : null}
          </Link>
        );
      })}
    </nav>
  );

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Desktop Sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 flex-col border-r border-slate-200 bg-white lg:flex dark:border-slate-800 dark:bg-slate-950">
        <div className="flex h-14 items-center gap-2.5 border-b border-slate-200 px-5 dark:border-slate-800">
          <div className="flex h-8 w-8 items-center justify-center rounded-md bg-[#1e3a5f] text-white dark:bg-blue-600">
            <ShieldCheck className="h-4 w-4" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-tight">EvidenceDesk</p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Grounded Document QA
            </p>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto">{renderNavLinks()}</div>

        <div className="border-t border-slate-200 p-4 dark:border-slate-800">
          <div className="rounded-md bg-slate-50 p-3 text-xs dark:bg-slate-900">
            <p className="font-semibold text-slate-700 dark:text-slate-200">
              Session Security
            </p>
            <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
              API keys remain in server-side HttpOnly session memory and are never stored in browser storage.
            </p>
          </div>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileNavOpen ? (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-950/50"
            onClick={() => setMobileNavOpen(false)}
          />
          <aside className="relative z-10 flex w-72 max-w-[85vw] flex-col bg-white shadow-xl dark:bg-slate-950">
            <div className="flex h-14 items-center justify-between border-b border-slate-200 px-4 dark:border-slate-800">
              <span className="flex items-center gap-2 text-sm font-semibold">
                <ShieldCheck className="h-4 w-4 text-[#1e3a5f] dark:text-blue-400" />
                EvidenceDesk
              </span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileNavOpen(false)}
                className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            {renderNavLinks(() => setMobileNavOpen(false))}
          </aside>
        </div>
      ) : null}

      {/* Main Column */}
      <div className="flex min-h-screen flex-col lg:pl-64">
        <header className="sticky top-0 z-20 flex min-h-14 flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white/95 px-3 py-2 backdrop-blur-xs lg:px-6 dark:border-slate-800 dark:bg-slate-950/95">
          <div className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileNavOpen(true)}
              className="shrink-0 rounded-md p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden dark:text-slate-300 dark:hover:bg-slate-800"
            >
              <Menu className="h-5 w-5" />
            </button>

            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              {session?.authenticated && session.workspace ? (
                <StatusBadge tone="navy" className="max-w-[160px] truncate sm:max-w-none" title={`Workspace ID: ${session.workspace.id}`}>
                  {session.workspace.name}
                </StatusBadge>
              ) : (
                <StatusBadge tone="neutral" className="hidden sm:inline-flex">
                  No Workspace Connected
                </StatusBadge>
              )}

              {healthQuery.isLoading ? (
                <StatusBadge tone="neutral">Checking Backend...</StatusBadge>
              ) : isReady ? (
                <StatusBadge tone="success">Backend Ready</StatusBadge>
              ) : health?.reachable ? (
                <StatusBadge tone="warning">Backend Degraded</StatusBadge>
              ) : (
                <StatusBadge tone="danger">Backend Unreachable</StatusBadge>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <Button
              variant="ghost"
              size="sm"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? (
                <>
                  <Sun className="h-4 w-4" />
                  <span className="hidden sm:inline">Light</span>
                </>
              ) : (
                <>
                  <Moon className="h-4 w-4" />
                  <span className="hidden sm:inline">Dark</span>
                </>
              )}
            </Button>

            {session?.authenticated ? (
              <Button
                variant="secondary"
                size="sm"
                onClick={handleLogout}
                disabled={loggingOut}
              >
                <LogOut className="h-3.5 w-3.5" />
                <span>{loggingOut ? "Disconnecting..." : "Disconnect"}</span>
              </Button>
            ) : (
              <Link href="/connect">
                <Button variant="primary" size="sm">
                  <KeyRound className="h-3.5 w-3.5" />
                  <span>Connect</span>
                </Button>
              </Link>
            )}
          </div>
        </header>

        <div className="flex flex-1">
          <main className="min-w-0 flex-1 px-4 py-6 lg:px-8">{children}</main>
          {inspector || inspectorNode ? (
            <aside
              aria-label="Evidence inspector"
              className="hidden w-96 shrink-0 border-l border-slate-200 bg-white p-4 xl:block dark:border-slate-800 dark:bg-slate-950"
            >
              {inspector ?? inspectorNode}
            </aside>
          ) : null}
        </div>
      </div>
    </div>
  );
}
