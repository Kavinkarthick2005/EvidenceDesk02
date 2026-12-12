"use client";

import * as React from "react";
import type { QACitation } from "@/types/api";
import { cn } from "@/lib/utils";

export interface SafeAnswerTextProps {
  text: string;
  citations: QACitation[];
  selectedMarkerId: number | null;
  onSelectCitation: (markerId: number) => void;
}

/**
 * Safely renders plain text / minimal markdown (paragraphs, lists, bold, inline code,
 * and [N] citation markers) without dangerouslySetInnerHTML, raw HTML, or external images.
 */
function renderInlineSegments(
  line: string,
  citationMap: Map<number, QACitation>,
  selectedMarkerId: number | null,
  onSelectCitation: (markerId: number) => void
): React.ReactNode[] {
  // Match [1], **bold**, or `code`
  const tokenRegex = /(\[\d+\]|\*\*[^*]+\*\*|`[^`]+`)/g;
  const parts = line.split(tokenRegex);

  return parts.map((part, idx) => {
    if (!part) {
      return null;
    }

    const citMatch = /^\[(\d+)\]$/.exec(part);
    if (citMatch) {
      const markerId = Number.parseInt(citMatch[1] ?? "", 10);
      const citation = citationMap.get(markerId);
      if (citation) {
        const isSelected = selectedMarkerId === markerId;
        return (
          <button
            key={`cit-${idx}-${markerId}`}
            type="button"
            onClick={() => onSelectCitation(markerId)}
            aria-label={`Inspect citation ${markerId} from ${citation.document_filename}`}
            aria-pressed={isSelected}
            className={cn(
              "mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold transition-colors",
              "focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#1e3a5f] dark:focus-visible:outline-blue-400 cursor-pointer",
              isSelected
                ? "bg-[#1e3a5f] text-white dark:bg-blue-500"
                : "bg-blue-100 text-[#1e3a5f] hover:bg-blue-200 dark:bg-blue-950 dark:text-blue-300 dark:hover:bg-blue-900"
            )}
          >
            [{markerId}]
          </button>
        );
      }
      return (
        <span
          key={`unmapped-${idx}`}
          className="mx-0.5 inline-flex items-center rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px] text-slate-500 dark:bg-slate-800 dark:text-slate-400"
          title="Unmapped citation marker"
        >
          [{markerId}]
        </span>
      );
    }

    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={`b-${idx}`}>{part.slice(2, -2)}</strong>;
    }

    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={`c-${idx}`}
          className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[12px] text-slate-800 dark:bg-slate-800 dark:text-slate-200"
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    return <React.Fragment key={`t-${idx}`}>{part}</React.Fragment>;
  });
}

export function SafeAnswerText({
  text,
  citations,
  selectedMarkerId,
  onSelectCitation,
}: SafeAnswerTextProps) {
  const citationMap = React.useMemo(() => {
    const map = new Map<number, QACitation>();
    for (const c of citations) {
      if (!map.has(c.marker_id)) {
        map.set(c.marker_id, c);
      }
    }
    return map;
  }, [citations]);

  const blocks = text.split(/\n{2,}/);

  return (
    <div className="space-y-3 text-sm leading-relaxed text-slate-800 dark:text-slate-200">
      {blocks.map((block, bIdx) => {
        const lines = block.split("\n").filter((l) => l.trim().length > 0);
        if (lines.length === 0) {
          return null;
        }
        const isBulletList = lines.every((l) => /^[-*]\s+/.test(l.trim()));
        const isNumberedList = lines.every((l) => /^\d+\.\s+/.test(l.trim()));

        if (isBulletList) {
          return (
            <ul key={`ul-${bIdx}`} className="list-disc space-y-1.5 pl-5">
              {lines.map((line, lIdx) => (
                <li key={`li-${lIdx}`}>
                  {renderInlineSegments(
                    line.trim().replace(/^[-*]\s+/, ""),
                    citationMap,
                    selectedMarkerId,
                    onSelectCitation
                  )}
                </li>
              ))}
            </ul>
          );
        }

        if (isNumberedList) {
          return (
            <ol key={`ol-${bIdx}`} className="list-decimal space-y-1.5 pl-5">
              {lines.map((line, lIdx) => (
                <li key={`oli-${lIdx}`}>
                  {renderInlineSegments(
                    line.trim().replace(/^\d+\.\s+/, ""),
                    citationMap,
                    selectedMarkerId,
                    onSelectCitation
                  )}
                </li>
              ))}
            </ol>
          );
        }

        return (
          <p key={`p-${bIdx}`} className="whitespace-pre-line break-words">
            {renderInlineSegments(
              lines.join("\n"),
              citationMap,
              selectedMarkerId,
              onSelectCitation
            )}
          </p>
        );
      })}
    </div>
  );
}
