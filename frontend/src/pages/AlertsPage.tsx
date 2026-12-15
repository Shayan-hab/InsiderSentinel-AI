import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../services/api";
import type { Alert } from "../types";
import LoadingState from "../components/LoadingState";
import RiskBadge from "../components/RiskBadge";

export default function AlertsPage() {
  const [items, setItems] = useState<Alert[]>([]);
  const [risk, setRisk] = useState("");
  const [status, setStatus] = useState("");
  const [q, setQ] = useState("");
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    const params = new URLSearchParams({ page: "1", page_size: "50" });
    if (risk) params.set("risk_level", risk);
    if (status) params.set("status", status);
    if (q) params.set("q", q);
    api
      .alerts(params.toString())
      .then((res) => setItems(res.items))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-semibold">Security Alerts</h1>
        <p className="mt-1 text-sm text-soc-muted">Detected behavioral deviations awaiting analyst review.</p>
      </div>
      <div className="flex flex-wrap gap-3">
        <input
          className="rounded-lg border border-soc-border bg-soc-panel px-3 py-2 text-sm"
          placeholder="Search…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
        <select className="rounded-lg border border-soc-border bg-soc-panel px-3 py-2 text-sm" value={risk} onChange={(e) => setRisk(e.target.value)}>
          <option value="">All risk levels</option>
          {["LOW", "MEDIUM", "HIGH", "CRITICAL"].map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
        </select>
        <select className="rounded-lg border border-soc-border bg-soc-panel px-3 py-2 text-sm" value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">All statuses</option>
          {["OPEN", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"].map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
        <button onClick={load} className="rounded-lg bg-soc-accent px-4 py-2 text-sm font-medium text-soc-bg">
          Filter
        </button>
      </div>
      {loading ? (
        <LoadingState />
      ) : (
        <div className="panel overflow-hidden">
          <table className="min-w-full text-sm">
            <thead className="text-left text-soc-muted">
              <tr>
                <th className="px-4 py-3">Alert ID</th>
                <th className="px-4 py-3">Employee</th>
                <th className="px-4 py-3">Timestamp</th>
                <th className="px-4 py-3">Category</th>
                <th className="px-4 py-3">Score</th>
                <th className="px-4 py-3">Risk</th>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">Status</th>
              </tr>
            </thead>
            <tbody>
              {items.map((a) => (
                <tr key={a.alert_id} className="border-t border-soc-border/70 hover:bg-white/[0.02]">
                  <td className="px-4 py-3 font-mono text-xs">
                    <Link className="text-soc-accent hover:underline" to={`/alerts/${a.alert_id}`}>
                      {a.alert_id}
                    </Link>
                  </td>
                  <td className="px-4 py-3">{a.employee_id}</td>
                  <td className="px-4 py-3 text-xs text-soc-muted">{a.timestamp}</td>
                  <td className="px-4 py-3">{a.anomaly_category}</td>
                  <td className="px-4 py-3 font-mono">{a.anomaly_score.toFixed(3)}</td>
                  <td className="px-4 py-3">
                    <RiskBadge level={a.risk_level} />
                  </td>
                  <td className="px-4 py-3">{a.detection_model}</td>
                  <td className="px-4 py-3">
                    <span className="chip bg-white/5 text-soc-muted">{a.status}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
