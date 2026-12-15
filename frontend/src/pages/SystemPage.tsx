import { useEffect, useState } from "react";
import { api } from "../services/api";
import LoadingState from "../components/LoadingState";

export default function SystemPage() {
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    api.systemHealth().then(setHealth);
  }, []);

  if (!health) return <LoadingState label="Loading system status…" />;
  const services = (health.services || {}) as Record<string, Record<string, unknown>>;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-semibold">System Monitoring</h1>
        <p className="mt-1 text-sm text-soc-muted">Service health for ingestion, storage, streaming, and ML inference.</p>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        {Object.entries(services).map(([name, info]) => (
          <div key={name} className="panel p-4">
            <div className="flex items-center justify-between">
              <h2 className="font-display text-lg capitalize">{name.replace("_", " ")}</h2>
              <span className="chip bg-soc-accent/15 text-soc-accent">{String(info.status)}</span>
            </div>
            <pre className="mt-3 overflow-auto rounded-lg bg-black/20 p-3 text-xs text-soc-muted">
              {JSON.stringify(info, null, 2)}
            </pre>
          </div>
        ))}
      </div>
      <div className="panel p-4 text-sm text-soc-muted">
        Data mode: <span className="text-soc-text">{String(health.data_mode)}</span> · Last processed event:{" "}
        <span className="font-mono text-soc-text">{String(health.last_processed_event || "—")}</span>
      </div>
    </div>
  );
}
