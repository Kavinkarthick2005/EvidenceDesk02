"use client";

import * as React from "react";
import { BookOpen, Check, Copy, FileText } from "lucide-react";
import type { QACitation, RetrievalStrategy } from "@/types/api";
import { cn } from "@/lib/utils";
import { StatusBadge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";

export interface EvidenceInspectorProps {
  citations: QACitation[];
  selectedMarkerId: number | null;
  onSelectCitation: (markerId: number) => void;
  strategyUsed?: RetrievalStrategy;
}

export function EvidenceInspector({
  citations,
  selectedMarkerId,
  onSelectCitation,
  strategyUsed,
}: EvidenceInspectorProps) {
  const [copiedId, setCopiedId] = React.useState<string | null>(null);

  const handleCopyExcerpt = async (citation: QACitation) => {
    try {
      await navigator.clipboard.writeText(citation.text);
      setCopiedId(citation.chunk_id);
      setTimeout(() => setCopiedId(null), 2000);
    } catch {
      // Clipboard API may be unavailable in restricted contexts
    }
  };

  return (
    <div className="flex h-full flex-col gap-4">
      <div className="border-b border-slate-200 pb-3 dark:border-slate-800">
        <div className="flex items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
            <BookOpen className="h-4 w-4 text-[#1e3a5f] dark:text-blue-400" />
            <span>Evidence Inspector</span>
          </h2>
          {strategyUsed ? <StatusBadge tone="navy">{strategyUsed}</StatusBadge> : null}
        </div>
        <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
          Retrieved evidence excerpts linked to answer citations. Reference existence confirms traceability, not semantic entailment of every claim.
        </p>
      </div>

      {citations.length === 0 ? (
        <EmptyState
          icon={<FileText className="h-4 w-4" />}
          title="No cited evidence"
          description="Submit a question or select a citation marker [1] in a grounded answer to inspect source excerpts."
        />
      ) : (
        <div className="space-y-3 overflow-y-auto pr-1">
          {citations.map((citation) => {
            const isSelected = selectedMarkerId === citation.marker_id;
            const pageLabel =
              citation.page_numbers && citation.page_numbers.length > 0
                ? `Pages ${citation.page_numbers.join(", ")}`
                : citation.page_number !== null && citation.page_number !== undefined
                  ? `Page ${citation.page_number}`
                  : null;

            return (
              <article
                key={`${citation.marker_id}-${citation.chunk_id}`}
                tabIndex={0}
                onClick={() => onSelectCitation(citation.marker_id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelectCitation(citation.marker_id);
                  }
                }}
                aria-label={`Citation ${citation.marker_id} excerpt from ${citation.document_filename}`}
                className={cn(
                  "rounded-lg border p-3.5 text-xs transition-colors cursor-pointer",
                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1e3a5f] dark:focus-visible:outline-blue-400",
                  isSelected
                    ? "border-[#1e3a5f] bg-blue-50/40 ring-1 ring-[#1e3a5f] dark:border-blue-500 dark:bg-blue-950/20 dark:ring-blue-500"
                    : "border-slate-200 bg-slate-50/60 hover:border-slate-300 dark:border-slate-800 dark:bg-slate-900/60 dark:hover:border-slate-700"
                )}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <StatusBadge tone={isSelected ? "navy" : "neutral"}>
                        [{citation.marker_id}]
                      </StatusBadge>
                      <span className="truncate font-semibold text-slate-900 dark:text-slate-100">
                        {citation.document_filename}
                      </span>
                    </div>
                    <p className="mt-1 font-mono text-[10px] text-slate-500">
                      Doc: {citation.document_id} · Chunk #{citation.chunk_index}
                    </p>
                  </div>
                  <Button
                    variant="ghost"
                    size="sm"
                    aria-label={`Copy excerpt for citation ${citation.marker_id}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      void handleCopyExcerpt(citation);
                    }}
                  >
                    {copiedId === citation.chunk_id ? (
                      <Check className="h-3.5 w-3.5 text-emerald-600" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                  </Button>
                </div>

                <div className="mt-2 flex flex-wrap gap-1.5 text-[10px] text-slate-600 dark:text-slate-400">
                  <span className="rounded bg-slate-200/70 px-1.5 py-0.5 font-mono dark:bg-slate-800">
                    Score: {citation.score.toFixed(3)}
                  </span>
                  {pageLabel ? (
                    <span className="rounded bg-slate-200/70 px-1.5 py-0.5 dark:bg-slate-800">
                      {pageLabel}
                    </span>
                  ) : null}
                  {citation.heading ? (
                    <span className="rounded bg-slate-200/70 px-1.5 py-0.5 dark:bg-slate-800">
                      {citation.heading}
                    </span>
                  ) : null}
                </div>

                <div className="mt-2.5 rounded border border-slate-200 bg-white p-2.5 dark:border-slate-800 dark:bg-slate-950">
                  <p className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                    Evidence excerpt
                  </p>
                  <p className="whitespace-pre-wrap break-words text-xs leading-relaxed text-slate-700 dark:text-slate-300">
                    {citation.text}
                  </p>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
