"use client";

import * as React from "react";
import { AlertTriangle, Check, Copy, KeyRound } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Dialog } from "@/components/ui/dialog";

export interface OneTimeSecretPayload {
  name: string;
  key: string;
  key_prefix: string;
  scopes: string[];
  expires_at: string | null;
}

export interface OneTimeSecretDialogProps {
  secret: OneTimeSecretPayload | null;
  onClose: () => void;
}

export function OneTimeSecretDialog({ secret, onClose }: OneTimeSecretDialogProps) {
  const [copied, setCopied] = React.useState(false);
  const [acknowledged, setAcknowledged] = React.useState(false);

  React.useEffect(() => {
    setCopied(false);
    setAcknowledged(false);
  }, [secret?.key_prefix]);

  const handleCopy = async () => {
    if (!secret) {
      return;
    }
    try {
      await navigator.clipboard.writeText(secret.key);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };

  return (
    <Dialog
      open={Boolean(secret)}
      onClose={onClose}
      title="API Key Issued — Save Secret Now"
      description="This plaintext API key is displayed once and cannot be retrieved again after closing this dialog."
    >
      {secret ? (
        <div className="space-y-4 text-xs">
          <div className="flex items-start gap-2 rounded-md border border-amber-200 bg-amber-50/80 p-3 text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <span>
              Store this key securely now. Only its prefix (<span className="font-mono">{secret.key_prefix}</span>) and cryptographic hash are retained on the server.
            </span>
          </div>

          <div>
            <p className="mb-1 font-medium text-slate-700 dark:text-slate-300">
              Key Name: {secret.name}
            </p>
            <div className="flex items-center gap-2 rounded-md border border-slate-300 bg-slate-50 p-2.5 dark:border-slate-700 dark:bg-slate-950">
              <KeyRound className="h-4 w-4 shrink-0 text-[#1e3a5f] dark:text-blue-400" />
              <code
                data-testid="one-time-secret-value"
                className="flex-1 break-all font-mono text-[11px] text-slate-900 dark:text-slate-100"
              >
                {secret.key}
              </code>
              <Button variant="secondary" size="sm" onClick={() => void handleCopy()}>
                {copied ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-600" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    <span>Copy</span>
                  </>
                )}
              </Button>
            </div>
          </div>

          <label className="flex items-center gap-2 text-slate-700 dark:text-slate-300">
            <input
              type="checkbox"
              checked={acknowledged}
              onChange={(e) => setAcknowledged(e.target.checked)}
            />
            <span>I have saved this API key secret securely.</span>
          </label>

          <div className="flex justify-end">
            <Button size="sm" disabled={!acknowledged} onClick={onClose}>
              Done &amp; Clear Secret
            </Button>
          </div>
        </div>
      ) : null}
    </Dialog>
  );
}
