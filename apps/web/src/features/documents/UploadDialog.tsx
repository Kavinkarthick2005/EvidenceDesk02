"use client";

import * as React from "react";
import { useQueryClient } from "@tanstack/react-query";
import { FileUp, Upload, X } from "lucide-react";
import { BffClientError, uploadBffDocument } from "@/lib/api/bff-client";
import { cn, formatBytes } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { ErrorState } from "@/components/ui/error-state";
import { useToast } from "@/components/ui/toast";

const MAX_CLIENT_FILE_BYTES = 25 * 1024 * 1024;
const ALLOWED_EXTENSIONS = [".pdf", ".md", ".markdown", ".txt"];

function validateCandidateFile(file: File): string | null {
  const lower = file.name.toLowerCase();
  const hasAllowedExt = ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
  if (!hasAllowedExt) {
    return `Unsupported file type for "${file.name}". Allowed: .pdf, .md, .markdown, .txt.`;
  }
  if (file.size === 0) {
    return `"${file.name}" is empty (0 bytes).`;
  }
  if (file.size > MAX_CLIENT_FILE_BYTES) {
    return `"${file.name}" (${formatBytes(file.size)}) exceeds the 25 MB upload limit.`;
  }
  return null;
}

export interface UploadDialogProps {
  open: boolean;
  onClose: () => void;
  onUploaded?: () => void;
}

export function UploadDialog({ open, onClose, onUploaded }: UploadDialogProps) {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const inputRef = React.useRef<HTMLInputElement>(null);
  const abortRef = React.useRef<AbortController | null>(null);

  const [selectedFiles, setSelectedFiles] = React.useState<File[]>([]);
  const [autoIngest, setAutoIngest] = React.useState(true);
  const [dragging, setDragging] = React.useState(false);
  const [uploading, setUploading] = React.useState(false);
  const [currentIndex, setCurrentIndex] = React.useState(0);
  const [progressPercent, setProgressPercent] = React.useState<number | null>(null);
  const [errorState, setErrorState] = React.useState<{
    message: string;
    requestId?: string | null;
  } | null>(null);

  const resetForm = React.useCallback(() => {
    setSelectedFiles([]);
    setErrorState(null);
    setProgressPercent(null);
    setCurrentIndex(0);
    setDragging(false);
  }, []);

  const handleClose = () => {
    if (uploading) {
      abortRef.current?.abort();
    }
    resetForm();
    onClose();
  };

  const addFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) {
      return;
    }
    setErrorState(null);
    const incoming = Array.from(fileList);
    for (const f of incoming) {
      const validationErr = validateCandidateFile(f);
      if (validationErr) {
        setErrorState({ message: validationErr });
        return;
      }
    }
    setSelectedFiles(incoming);
  };

  const handleUpload = async () => {
    if (uploading || selectedFiles.length === 0) {
      return;
    }
    setErrorState(null);
    setUploading(true);

    let uploadedCount = 0;
    try {
      for (let i = 0; i < selectedFiles.length; i += 1) {
        const file = selectedFiles[i];
        if (!file) {
          continue;
        }
        setCurrentIndex(i);
        setProgressPercent(null);
        const controller = new AbortController();
        abortRef.current = controller;

        await uploadBffDocument({
          file,
          autoIngest,
          signal: controller.signal,
          onProgress: (evt) => setProgressPercent(evt.percent),
        });
        uploadedCount += 1;
      }

      await queryClient.invalidateQueries({ queryKey: ["documents"] });
      await queryClient.invalidateQueries({ queryKey: ["ingestion"] });
      pushToast({
        title: uploadedCount === 1 ? "Document uploaded" : `${uploadedCount} documents uploaded`,
        description: autoIngest
          ? "Durable ingestion was queued automatically."
          : "Document saved without automatic ingestion.",
        tone: "success",
      });
      onUploaded?.();
      resetForm();
      onClose();
    } catch (err) {
      if (err instanceof BffClientError) {
        if (err.status === 504 || err.code === "network_error") {
          // Do not assume a timed-out upload definitely failed; refresh library state first.
          await queryClient.invalidateQueries({ queryKey: ["documents"] });
        }
        setErrorState({
          message:
            err.retryAfter && (err.status === 429 || err.status === 503)
              ? `${err.message} (Retry after ${err.retryAfter}s)`
              : err.message,
          requestId: err.requestId,
        });
      } else {
        setErrorState({ message: "Unexpected error during upload." });
      }
    } finally {
      abortRef.current = null;
      setUploading(false);
    }
  };

  return (
    <Dialog
      open={open}
      onClose={handleClose}
      title="Upload Document"
      description="Supported formats: PDF (.pdf), Markdown (.md, .markdown), and plain text (.txt) up to 25 MB."
    >
      <div className="space-y-4">
        {errorState ? (
          <ErrorState
            title="Upload failed"
            message={errorState.message}
            requestId={errorState.requestId}
          />
        ) : null}

        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!uploading) {
              setDragging(true);
            }
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            if (!uploading) {
              addFiles(e.dataTransfer.files);
            }
          }}
          className={cn(
            "flex flex-col items-center justify-center rounded-lg border border-dashed px-4 py-6 text-center transition-colors",
            dragging
              ? "border-[#1e3a5f] bg-blue-50/50 dark:border-blue-400 dark:bg-blue-950/30"
              : "border-slate-300 bg-slate-50/70 dark:border-slate-700 dark:bg-slate-950/60"
          )}
        >
          <FileUp className="mb-2 h-6 w-6 text-slate-500 dark:text-slate-400" />
          <p className="text-xs font-medium text-slate-700 dark:text-slate-200">
            Drag and drop file(s) here, or browse from disk
          </p>
          <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
            Sequential queue (1 file per request) · Max 25 MB per file
          </p>
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.md,.markdown,.txt"
            multiple
            disabled={uploading}
            aria-label="Choose document files"
            className="sr-only"
            onChange={(e) => addFiles(e.target.files)}
          />
          <Button
            variant="secondary"
            size="sm"
            className="mt-3"
            disabled={uploading}
            onClick={() => inputRef.current?.click()}
          >
            Select File(s)
          </Button>
        </div>

        {selectedFiles.length > 0 ? (
          <div className="max-h-36 space-y-1.5 overflow-y-auto rounded-md border border-slate-200 p-2.5 text-xs dark:border-slate-800">
            {selectedFiles.map((file, idx) => (
              <div key={`${file.name}-${idx}`} className="flex items-center justify-between gap-2">
                <span className="truncate font-medium text-slate-800 dark:text-slate-200">
                  {file.name}
                </span>
                <div className="flex shrink-0 items-center gap-2 text-slate-500">
                  <span>{formatBytes(file.size)}</span>
                  {!uploading ? (
                    <button
                      type="button"
                      aria-label={`Remove ${file.name}`}
                      onClick={() =>
                        setSelectedFiles((prev) => prev.filter((_, itemIdx) => itemIdx !== idx))
                      }
                      className="rounded p-0.5 hover:bg-slate-100 dark:hover:bg-slate-800"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  ) : null}
                </div>
              </div>
            ))}
          </div>
        ) : null}

        <label className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300">
          <input
            type="checkbox"
            checked={autoIngest}
            disabled={uploading}
            onChange={(e) => setAutoIngest(e.target.checked)}
            className="h-4 w-4 rounded border-slate-300 text-[#1e3a5f]"
          />
          <span>Automatically enqueue durable ingestion after upload</span>
        </label>

        {uploading ? (
          <div aria-live="polite" className="space-y-1.5">
            <div className="flex justify-between text-[11px] text-slate-600 dark:text-slate-400">
              <span>
                Uploading file {currentIndex + 1} of {selectedFiles.length}...
              </span>
              {progressPercent !== null ? <span>{progressPercent}%</span> : <span>In progress</span>}
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
              {progressPercent !== null ? (
                <div
                  className="h-full bg-[#1e3a5f] transition-all dark:bg-blue-500"
                  style={{ width: `${progressPercent}%` }}
                />
              ) : (
                <div className="h-full w-1/2 animate-pulse bg-[#1e3a5f] dark:bg-blue-500" />
              )}
            </div>
          </div>
        ) : null}

        <div className="flex justify-end gap-2 pt-1">
          {uploading ? (
            <Button
              variant="danger"
              size="sm"
              onClick={() => abortRef.current?.abort()}
            >
              Cancel Upload
            </Button>
          ) : (
            <Button variant="secondary" size="sm" onClick={handleClose}>
              Cancel
            </Button>
          )}
          <Button
            size="sm"
            disabled={uploading || selectedFiles.length === 0}
            onClick={handleUpload}
          >
            <Upload className="h-3.5 w-3.5" />
            <span>{uploading ? "Uploading..." : "Upload"}</span>
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
