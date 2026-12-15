import { FormEvent, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../services/api";
import type { Alert } from "../types";
import LoadingState from "../components/LoadingState";
import RiskBadge from "../components/RiskBadge";

export default function AlertInvestigationPage() {
  const { alertId } = useParams();
  const [alert, setAlert] = useState<Alert | null>(null);
  const [note, setNote] = useState("");
  const [status, setStatus] = useState("INVESTIGATING");
  const [busy, setBusy] = useState(false);

  const reload = () => {
    if (!alertId) return;
    api.alert(alertId).then(setAlert);
  };

  useEffect(() => {
    reload();
  }, [alertId]);

  const onStatus = async (e: FormEvent) => {
    e.preventDefault();
    if (!alertId) return;
    setBusy(true);
    try {
      await api.updateAlertStatus(alertId, status, note || undefined);
      setNote("");
      reload();
    } finally {
      setBusy(false);
    }
  };

  const onInvestigate = async () => {
    if (!alertId) return;
    setBusy(true);
    try {
      await api.createInvestigation(alertId, "Opened from investigation console");
      reload();
    } finally {
      setBusy(false);
    }
  };

  if (!alert) return <LoadingState label="Loading alert investigation…" />;

  const contrib = alert.contributing_features || [];
  const detail = alert.explanation_detail as Record<string, unknown> | undefined;

  return (
    <div className="space-y-6">
      <div>
        <Link to="/alerts" className="text-sm text-soc-accent hover:underline">
          ← Alerts
        </Link>
        <div className="mt-2 flex flex-wrap items-center gap-3">
          <h1 className="font-display text-2xl font-semibold font-mono">{alert.alert_id}</h1>
          <RiskBadge level={alert.risk_level} />
          <span className="chip bg-white/5 text-soc-muted">{alert.status}</span>
        </div>
        <p className="mt-1 text-sm text-soc-muted">
          Employee{" "}
          <Link className="text-soc-accent hover:underline" to={`/employees/${alert.employee_id}`}>
            {alert.employee_id}
          </Link>{" "}
          · {alert.detection_model} · score {alert.anomaly_score.toFixed(3)}
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="panel p-4 lg:col-span-2 space-y-3">
          <h2 className="text-sm font-medium text-soc-muted">Alert summary</h2>
          <p className="text-sm leading-relaxed">{alert.explanation}</p>
          <div className="text-xs text-soc-muted">
            Category: {alert.anomaly_category} · Mode: {alert.data_mode || "synthetic"}
          </div>
          {detail?.approximation_note ? (
            <p className="rounded-lg border border-soc-border/70 bg-black/20 p-3 text-xs text-soc-muted">
              {String(detail.approximation_note)}
            </p>
          ) : null}
        </div>
        <div className="panel p-4 space-y-3">
          <h2 className="text-sm font-medium text-soc-muted">Model scores</h2>
          {Object.entries(alert.model_scores || {}).map(([k, v]) => (
            <div key={k} className="flex justify-between text-sm">
              <span className="text-soc-muted">{k}</span>
              <span className="font-mono">{Number(v).toFixed(3)}</span>
            </div>
          ))}
          <button
            disabled={busy}
            onClick={onInvestigate}
            className="mt-2 w-full rounded-lg border border-soc-accent/40 px-3 py-2 text-sm text-soc-accent hover:bg-soc-accent/10"
          >
            Open investigation
          </button>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="panel p-4">
          <h2 className="mb-3 text-sm font-medium text-soc-muted">Contributing behavioral features (SHAP)</h2>
          {contrib.length === 0 ? (
            <p className="text-sm text-soc-muted">No feature attributions stored.</p>
          ) : (
            <div className="space-y-2">
              {contrib.map((c, idx) => (
                <div key={idx} className="flex items-center justify-between rounded border border-soc-border/60 px-3 py-2 text-sm">
                  <span>{String(c.friendly_name || c.feature)}</span>
                  <span className="font-mono text-soc-accent">{Number(c.shap_value || 0).toFixed(3)}</span>
                </div>
              ))}
            </div>
          )}
        </div>
        <div className="panel p-4">
          <h2 className="mb-3 text-sm font-medium text-soc-muted">Analyst actions</h2>
          <form onSubmit={onStatus} className="space-y-3">
            <select
              className="w-full rounded-lg border border-soc-border bg-soc-bg px-3 py-2 text-sm"
              value={status}
              onChange={(e) => setStatus(e.target.value)}
            >
              {["OPEN", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"].map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
            <textarea
              className="w-full rounded-lg border border-soc-border bg-soc-bg px-3 py-2 text-sm"
              rows={4}
              placeholder="Investigation note…"
              value={note}
              onChange={(e) => setNote(e.target.value)}
            />
            <button
              disabled={busy}
              className="rounded-lg bg-soc-accent px-4 py-2 text-sm font-medium text-soc-bg disabled:opacity-60"
            >
              Update status
            </button>
          </form>
          <div className="mt-4 space-y-2">
            <h3 className="text-xs uppercase tracking-wider text-soc-muted">Notes</h3>
            {(alert.notes || []).map((n, i) => (
              <div key={i} className="rounded border border-soc-border/50 px-3 py-2 text-xs text-soc-muted">
                <div className="font-mono">{String(n.timestamp)} · {String(n.actor)}</div>
                <div className="mt-1 text-soc-text">{String(n.note)}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="panel overflow-hidden">
        <div className="border-b border-soc-border px-4 py-3 text-sm text-soc-muted">Related event timeline</div>
        <table className="min-w-full text-sm">
          <thead className="text-left text-soc-muted">
            <tr>
              <th className="px-4 py-3">Time</th>
              <th className="px-4 py-3">Type</th>
              <th className="px-4 py-3">Resource</th>
              <th className="px-4 py-3">Device</th>
            </tr>
          </thead>
          <tbody>
            {(alert.timeline || []).map((e) => (
              <tr key={String(e.event_id)} className="border-t border-soc-border/70">
                <td className="px-4 py-2 font-mono text-xs">{String(e.timestamp)}</td>
                <td className="px-4 py-2">{String(e.event_type)}</td>
                <td className="px-4 py-2 text-soc-muted">{String(e.resource || "—")}</td>
                <td className="px-4 py-2 text-soc-muted">{String(e.device_id || "—")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
