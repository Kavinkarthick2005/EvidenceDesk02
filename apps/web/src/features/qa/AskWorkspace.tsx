"use client";

import * as React from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import {
  BookOpen,
  Check,
  Copy,
  FileText,
  Info,
  KeyRound,
  MessageSquareText,
  Send,
  Square,
  Trash2,
  X,
} from "lucide-react";
import {
  askBffQuestion,
  BffClientError,
  fetchBffDocuments,
  fetchBffSession,
} from "@/lib/api/bff-client";
import type { QAResponse, RetrievalStrategy } from "@/types/api";
import { useEvidenceInspector } from "@/components/layout/InspectorContext";
import { StatusBadge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import { EvidenceInspector } from "@/features/qa/EvidenceInspector";
import { SafeAnswerText } from "@/features/qa/SafeAnswerText";

const MAX_HISTORY_ENTRIES = 20;

interface QAEntry {
  id: string;
  query: string;
  strategy: RetrievalStrategy;
  response: QAResponse;
  requestId: string | null;
  elapsedMs: number;
}

const STRATEGY_HELP: Record<RetrievalStrategy, string> = {
  hybrid_rrf: "Hybrid: combines semantic and keyword retrieval (recommended).",
  dense_only: "Dense: semantic similarity across embedded passages.",
  lexical_only: "Lexical: exact keyword matching (may miss paraphrased evidence).",
};

export function AskWorkspace() {
  const { setInspectorNode } = useEvidenceInspector();

  const [question, setQuestion] = React.useState("");
  const [strategy, setStrategy] = React.useState<RetrievalStrategy>("hybrid_rrf");
  const [docSkip, setDocSkip] = React.useState(0);
  const [selectedDocIds, setSelectedDocIds] = React.useState<string[]>([]);
  const [entries, setEntries] = React.useState<QAEntry[]>([]);
  const [activeEntryId, setActiveEntryId] = React.useState<string | null>(null);
  const [selectedMarkerId, setSelectedMarkerId] = React.useState<number | null>(null);
  const [mobileDrawerOpen, setMobileDrawerOpen] = React.useState(false);

  const [submitting, setSubmitting] = React.useState(false);
  const [elapsedSeconds, setElapsedSeconds] = React.useState(0);
  const [copiedEntryId, setCopiedEntryId] = React.useState<string | null>(null);
  const [errorState, setErrorState] = React.useState<{
    message: string;
    requestId?: string | null;
    retryAfter?: string | null;
  } | null>(null);

  const abortRef = React.useRef<AbortController | null>(null);
  const activeWorkspaceRef = React.useRef<string | null>(null);

  const sessionQuery = useQuery({
    queryKey: ["session"],
    queryFn: fetchBffSession,
  });

  const isAuthenticated = Boolean(sessionQuery.data?.authenticated);
  const workspaceId = sessionQuery.data?.workspace?.id ?? null;

  const readyDocsQuery = useQuery({
    queryKey: ["documents", workspaceId ?? "none", docSkip, 50, "ready"],
    queryFn: () => fetchBffDocuments(docSkip, 50, "ready"),
    enabled: isAuthenticated,
  });

  const allDocsQuery = useQuery({
    queryKey: ["documents", workspaceId ?? "none", 0, 1, ""],
    queryFn: () => fetchBffDocuments(0, 1, ""),
    enabled: isAuthenticated,
  });

  // Clear sensitive QA state on logout, session expiry, or workspace change
  React.useEffect(() => {
    if (activeWorkspaceRef.current !== workspaceId || !isAuthenticated) {
      abortRef.current?.abort();
      setEntries([]);
      setActiveEntryId(null);
      setSelectedMarkerId(null);
      setDocSkip(0);
      setSelectedDocIds([]);
      setErrorState(null);
      setMobileDrawerOpen(false);
    }
    activeWorkspaceRef.current = isAuthenticated ? workspaceId : null;
  }, [workspaceId, isAuthenticated]);

  // Accurate elapsed-time counter while waiting on synchronous QA
  React.useEffect(() => {
    if (!submitting) {
      setElapsedSeconds(0);
      return;
    }
    const started = Date.now();
    const timer = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - started) / 100) / 10);
    }, 200);
    return () => window.clearInterval(timer);
  }, [submitting]);

  const activeEntry = React.useMemo(
    () => entries.find((e) => e.id === activeEntryId) ?? entries[entries.length - 1] ?? null,
    [entries, activeEntryId]
  );

  // Project Evidence Inspector into AppShell's desktop right-hand slot
  React.useEffect(() => {
    if (!isAuthenticated) {
      setInspectorNode(null);
      return;
    }
    setInspectorNode(
      <EvidenceInspector
        citations={activeEntry?.response.citations ?? []}
        selectedMarkerId={selectedMarkerId}
        onSelectCitation={(markerId) => setSelectedMarkerId(markerId)}
        strategyUsed={activeEntry?.strategy}
      />
    );
    return () => setInspectorNode(null);
  }, [isAuthenticated, activeEntry, selectedMarkerId, setInspectorNode]);

  const readyDocs = readyDocsQuery.data?.items ?? [];
  const totalReadyDocs = readyDocsQuery.data?.total ?? 0;
  const totalDocs = allDocsQuery.data?.total ?? 0;

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (submitting || !isAuthenticated) {
      return;
    }
    const trimmed = question.trim();
    if (!trimmed) {
      setErrorState({ message: "Please enter a question." });
      return;
    }

    const requestWorkspaceId = workspaceId;
    const controller = new AbortController();
    abortRef.current = controller;
    setSubmitting(true);
    setErrorState(null);

    const startedAt = performance.now();
    try {
      const validSelectedIds = selectedDocIds.slice(0, 50);
      const { data, requestId } = await askBffQuestion(
        {
          query: trimmed,
          strategy,
          top_k: 5,
          document_ids: validSelectedIds.length > 0 ? validSelectedIds : null,
        },
        controller.signal
      );

      // Ignore stale responses if workspace or session changed mid-flight
      if (activeWorkspaceRef.current !== requestWorkspaceId) {
        return;
      }

      const elapsedMs = Math.round(performance.now() - startedAt);
      const entry: QAEntry = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        query: trimmed,
        strategy,
        response: data,
        requestId,
        elapsedMs,
      };
      setEntries((prev) => [...prev.slice(-(MAX_HISTORY_ENTRIES - 1)), entry]);
      setActiveEntryId(entry.id);
      setSelectedMarkerId(data.citations[0]?.marker_id ?? null);
      setQuestion("");
    } catch (err) {
      if (activeWorkspaceRef.current !== requestWorkspaceId) {
        return;
      }
      if (err instanceof Error && err.name === "AbortError") {
        setErrorState({
          message:
            "Request cancelled in browser. Note: server-side processing may continue briefly.",
        });
      } else if (err instanceof BffClientError) {
        setErrorState({
          message: err.message,
          requestId: err.requestId,
          retryAfter: err.retryAfter,
        });
      } else {
        setErrorState({
          message: "Unable to complete grounded QA request.",
        });
      }
    } finally {
      abortRef.current = null;
      setSubmitting(false);
    }
  };

  const handleCopyAnswer = async (entry: QAEntry) => {
    try {
      await navigator.clipboard.writeText(entry.response.answer);
      setCopiedEntryId(entry.id);
      setTimeout(() => setCopiedEntryId(null), 2000);
    } catch {
      // ignore clipboard errors
    }
  };

  if (!isAuthenticated) {
    return (
      <div className="space-y-6">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Ask EvidenceDesk
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Evidence-grounded question answering with citation verification.
          </p>
        </div>
        <EmptyState
          icon={<KeyRound className="h-5 w-5" />}
          title="Connect a workspace to ask questions"
          description="Authenticate with a scoped workspace API key to query ingested documents."
          action={
            <Link href="/connect">
              <Button size="sm">Connect Workspace</Button>
            </Link>
          }
        />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Ask EvidenceDesk
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Independent document questions — prior questions are not sent to the model.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {activeEntry && activeEntry.response.citations.length > 0 ? (
            <Button
              variant="secondary"
              size="sm"
              className="xl:hidden"
              onClick={() => setMobileDrawerOpen(true)}
            >
              <BookOpen className="h-3.5 w-3.5" />
              <span>Evidence ({activeEntry.response.citations.length})</span>
            </Button>
          ) : null}
          {entries.length > 0 ? (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => {
                setEntries([]);
                setActiveEntryId(null);
                setSelectedMarkerId(null);
              }}
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>Clear Results</span>
            </Button>
          ) : null}
        </div>
      </div>

      {/* Empty / No Ready Documents States */}
      {readyDocsQuery.isLoading || allDocsQuery.isLoading ? (
        <Skeleton className="h-28 w-full" />
      ) : totalDocs === 0 ? (
        <EmptyState
          icon={<FileText className="h-5 w-5" />}
          title="This workspace has no documents yet"
          description="Upload and ingest at least one PDF, Markdown, or text document before asking questions."
          action={
            <Link href="/documents">
              <Button size="sm">Go to Document Library</Button>
            </Link>
          }
        />
      ) : readyDocs.length === 0 ? (
        <EmptyState
          icon={<FileText className="h-5 w-5" />}
          title="No ready documents available for QA"
          description="Documents are uploaded or currently processing. Check Durable Ingestion Status until at least one document is ready."
          action={
            <Link href="/ingestion">
              <Button size="sm">View Ingestion Status</Button>
            </Link>
          }
        />
      ) : null}

      {/* Question Form */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="flex items-center gap-2">
            <MessageSquareText className="h-4 w-4 text-[#1e3a5f] dark:text-blue-400" />
            <span>Ask a Grounded Question</span>
          </CardTitle>
          <CardDescription>
            Synchronous request (no token streaming). Enter submits; Shift+Enter inserts a newline.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleSubmit} className="space-y-4">
            {errorState ? (
              <ErrorState
                title="Question could not be answered"
                message={
                  errorState.retryAfter
                    ? `${errorState.message} (Retry after ${errorState.retryAfter}s)`
                    : errorState.message
                }
                requestId={errorState.requestId}
              />
            ) : null}

            <div className="space-y-1.5">
              <label
                htmlFor="qa-question-input"
                className="block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Question
              </label>
              <textarea
                id="qa-question-input"
                rows={3}
                maxLength={2000}
                value={question}
                disabled={submitting}
                placeholder="Ask a question grounded in your workspace documents..."
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void handleSubmit();
                  }
                }}
                className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-xs placeholder:text-slate-400 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#1e3a5f] disabled:opacity-50 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:focus-visible:outline-blue-400"
              />
              <div className="flex justify-between text-[11px] text-slate-500">
                <span>{STRATEGY_HELP[strategy]}</span>
                <span>{question.length} / 2000</span>
              </div>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="space-y-1">
                <label
                  htmlFor="qa-strategy-select"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300"
                >
                  Retrieval Strategy
                </label>
                <select
                  id="qa-strategy-select"
                  value={strategy}
                  disabled={submitting}
                  onChange={(e) => setStrategy(e.target.value as RetrievalStrategy)}
                  className="h-9 w-full rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-800 focus-visible:outline-2 focus-visible:outline-[#1e3a5f] dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
                >
                  <option value="hybrid_rrf">Hybrid (hybrid_rrf — Recommended)</option>
                  <option value="dense_only">Dense Semantic (dense_only)</option>
                  <option value="lexical_only">Lexical Keyword (lexical_only)</option>
                </select>
              </div>

              <div className="space-y-1">
                <span className="block text-xs font-medium text-slate-700 dark:text-slate-300">
                  Document Scope ({selectedDocIds.length === 0 ? "All ready" : `${selectedDocIds.length} selected`}{totalReadyDocs > 50 ? ` · ${totalReadyDocs} discoverable` : ""})
                </span>
                <div className="max-h-24 overflow-y-auto rounded-md border border-slate-300 bg-white p-2 text-xs dark:border-slate-700 dark:bg-slate-950">
                  {readyDocs.length === 0 ? (
                    <span className="text-slate-400">No ready documents</span>
                  ) : (
                    readyDocs.map((doc) => {
                      const checked = selectedDocIds.includes(doc.id);
                      return (
                        <label key={doc.id} className="flex items-center gap-2 py-0.5">
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={submitting || (!checked && selectedDocIds.length >= 50)}
                            onChange={(e) => {
                              setSelectedDocIds((prev) =>
                                e.target.checked
                                  ? [...prev, doc.id].slice(0, 50)
                                  : prev.filter((id) => id !== doc.id)
                              );
                            }}
                          />
                          <span className="truncate">{doc.original_filename}</span>
                        </label>
                      );
                    })
                  )}
                </div>
                {totalReadyDocs > 50 ? (
                  <div className="flex items-center justify-between pt-1 text-[11px] text-slate-500">
                    <span>
                      Showing {docSkip + 1}–{Math.min(docSkip + readyDocs.length, totalReadyDocs)} of {totalReadyDocs}
                    </span>
                    <div className="flex gap-1">
                      <Button
                        variant="ghost"
                        size="sm"
                        disabled={docSkip === 0}
                        onClick={() => setDocSkip((prev) => Math.max(0, prev - 50))}
                      >
                        Prev 50
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        disabled={docSkip + 50 >= totalReadyDocs}
                        onClick={() => setDocSkip((prev) => prev + 50)}
                      >
                        Next 50
                      </Button>
                    </div>
                  </div>
                ) : null}
              </div>
            </div>

            <div className="flex items-center justify-between gap-3">
              {submitting ? (
                <div aria-live="polite" className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
                  <span className="inline-block h-2.5 w-2.5 animate-pulse rounded-full bg-[#1e3a5f] dark:bg-blue-400" />
                  <span>
                    Retrieving evidence &amp; generating answer... End-to-end request time:{" "}
                    {elapsedSeconds.toFixed(1)}s
                  </span>
                </div>
              ) : (
                <span />
              )}

              <div className="flex items-center gap-2">
                {submitting ? (
                  <Button
                    variant="danger"
                    size="sm"
                    onClick={() => abortRef.current?.abort()}
                  >
                    <Square className="h-3.5 w-3.5" />
                    <span>Cancel Request</span>
                  </Button>
                ) : null}
                <Button type="submit" size="sm" disabled={submitting || readyDocs.length === 0}>
                  <Send className="h-3.5 w-3.5" />
                  <span>{submitting ? "Running..." : "Ask Question"}</span>
                </Button>
              </div>
            </div>
          </form>
        </CardContent>
      </Card>

      {/* Answer & Abstention Cards */}
      <div className="space-y-4">
        {entries
          .slice()
          .reverse()
          .map((entry) => {
            const isAbstained = entry.response.is_abstained;
            const isCurrent = activeEntry?.id === entry.id;

            return (
              <Card
                key={entry.id}
                className={isCurrent ? "ring-1 ring-[#1e3a5f]/30 dark:ring-blue-500/40" : undefined}
              >
                <CardHeader className="flex flex-row items-start justify-between gap-4">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      {isAbstained ? (
                        <StatusBadge tone="warning">Abstained (Insufficient Evidence)</StatusBadge>
                      ) : (
                        <>
                          <StatusBadge tone="success">
                            Grounded Answer ({entry.response.citations.length} citations)
                          </StatusBadge>
                          {!entry.response.is_valid_citations ? (
                            <StatusBadge tone="warning">Citation validation warning</StatusBadge>
                          ) : null}
                        </>
                      )}
                      <StatusBadge tone="neutral">{entry.strategy}</StatusBadge>
                      <span className="text-[11px] text-slate-500">
                        End-to-end request time: {(entry.elapsedMs / 1000).toFixed(2)}s
                      </span>
                    </div>
                    <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                      {entry.query}
                    </p>
                  </div>

                  <div className="flex shrink-0 items-center gap-1.5">
                    <Button
                      variant="ghost"
                      size="sm"
                      aria-label="Copy answer"
                      onClick={() => void handleCopyAnswer(entry)}
                    >
                      {copiedEntryId === entry.id ? (
                        <Check className="h-3.5 w-3.5 text-emerald-600" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                      <span>Copy</span>
                    </Button>
                  </div>
                </CardHeader>

                <CardContent className="space-y-3">
                  {isAbstained ? (
                    <div className="rounded-md border border-amber-200 bg-amber-50/70 p-3.5 text-xs text-amber-950 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-200">
                      <p className="font-medium">{entry.response.answer}</p>
                      <p className="mt-1.5 text-[11px] text-amber-800 dark:text-amber-300">
                        Reason: <span className="font-mono">{entry.response.abstention_reason ?? "unspecified"}</span>
                        {entry.response.abstention_tier
                          ? ` (${entry.response.abstention_tier})`
                          : ""}
                      </p>
                      <p className="mt-1 text-[11px] text-amber-800/90 dark:text-amber-300/90">
                        Try uploading relevant documents, clearing restrictive document filters, or rephrasing your question.
                      </p>
                    </div>
                  ) : (
                    <SafeAnswerText
                      text={entry.response.answer}
                      citations={entry.response.citations}
                      selectedMarkerId={isCurrent ? selectedMarkerId : null}
                      onSelectCitation={(markerId) => {
                        setActiveEntryId(entry.id);
                        setSelectedMarkerId(markerId);
                        setMobileDrawerOpen(true);
                      }}
                    />
                  )}

                  {entry.requestId ? (
                    <details className="text-[11px] text-slate-500 dark:text-slate-400">
                      <summary className="inline-flex cursor-pointer items-center gap-1 hover:text-slate-700 dark:hover:text-slate-200">
                        <Info className="h-3 w-3" />
                        <span>Diagnostics</span>
                      </summary>
                      <p className="mt-1 font-mono">X-Request-ID: {entry.requestId}</p>
                    </details>
                  ) : null}
                </CardContent>
              </Card>
            );
          })}
      </div>

      {/* Mobile Evidence Inspector Drawer */}
      {mobileDrawerOpen ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Mobile evidence inspector"
          className="fixed inset-0 z-50 flex justify-end bg-slate-950/50 xl:hidden"
          onClick={() => setMobileDrawerOpen(false)}
        >
          <div
            className="flex h-full w-full max-w-md flex-col bg-white p-4 shadow-xl dark:bg-slate-950"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-2 flex justify-end">
              <Button
                variant="ghost"
                size="sm"
                aria-label="Close evidence inspector"
                onClick={() => setMobileDrawerOpen(false)}
              >
                <X className="h-4 w-4" />
                <span>Close</span>
              </Button>
            </div>
            <EvidenceInspector
              citations={activeEntry?.response.citations ?? []}
              selectedMarkerId={selectedMarkerId}
              onSelectCitation={(markerId) => setSelectedMarkerId(markerId)}
              strategyUsed={activeEntry?.strategy}
            />
          </div>
        </div>
      ) : null}
    </div>
  );
}
