"use client";

import * as React from "react";
import { useQueryClient } from "@tanstack/react-query";
import { BffClientError, deleteBffDocument } from "@/lib/api/bff-client";
import type { DocumentResponse } from "@/types/api";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";
import { ErrorState } from "@/components/ui/error-state";
import { useToast } from "@/components/ui/toast";

export interface DeleteDocumentDialogProps {
  document: DocumentResponse | null;
  onClose: () => void;
}

export function DeleteDocumentDialog({ document, onClose }: DeleteDocumentDialogProps) {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const [deleting, setDeleting] = React.useState(false);
  const [errorState, setErrorState] = React.useState<{
    message: string;
    requestId?: string | null;
  } | null>(null);

  React.useEffect(() => {
    setErrorState(null);
  }, [document?.id]);

  const handleDelete = async () => {
    if (!document || deleting) {
      return;
    }
    setDeleting(true);
    setErrorState(null);
    try {
      await deleteBffDocument(document.id);
      await queryClient.invalidateQueries({ queryKey: ["documents"] });
      await queryClient.invalidateQueries({ queryKey: ["ingestion"] });
      pushToast({
        title: "Document deleted",
        description: `"${document.original_filename}" and its indexed evidence were removed.`,
        tone: "info",
      });
      onClose();
    } catch (err) {
      if (err instanceof BffClientError) {
        setErrorState({ message: err.message, requestId: err.requestId });
      } else {
        setErrorState({ message: "Unable to delete document." });
      }
    } finally {
      setDeleting(false);
    }
  };

  return (
    <Dialog
      open={Boolean(document)}
      onClose={() => {
        if (!deleting) {
          onClose();
        }
      }}
      title="Delete Document"
      description="This action permanently removes the document, any active ingestion job, and all indexed chunks and embeddings."
    >
      <div className="space-y-4">
        {errorState ? (
          <ErrorState
            title="Deletion failed"
            message={errorState.message}
            requestId={errorState.requestId}
          />
        ) : null}

        {document ? (
          <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-950">
            <p className="font-semibold text-slate-900 dark:text-slate-100">
              {document.original_filename}
            </p>
            <p className="mt-0.5 font-mono text-[11px] text-slate-500">ID: {document.id}</p>
          </div>
        ) : null}

        <div className="flex justify-end gap-2">
          <Button variant="secondary" size="sm" disabled={deleting} onClick={onClose}>
            Cancel
          </Button>
          <Button variant="danger" size="sm" disabled={deleting} onClick={handleDelete}>
            {deleting ? "Deleting..." : "Confirm Delete"}
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
