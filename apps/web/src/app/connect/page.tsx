import { ConnectForm } from "@/features/auth/ConnectForm";

export default function ConnectPage() {
  return (
    <div className="space-y-6 py-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
          Workspace Connection
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Authenticate using an EvidenceDesk workspace API key to inspect documents and prepare grounded queries.
        </p>
      </div>
      <ConnectForm />
    </div>
  );
}
