import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../services/api";
import type { Alert, Employee } from "../types";
import LoadingState from "../components/LoadingState";
import RiskBadge from "../components/RiskBadge";

export default function EmployeeProfilePage() {
  const { employeeId } = useParams();
  const [employee, setEmployee] = useState<Employee | null>(null);
  const [activity, setActivity] = useState<Array<Record<string, unknown>>>([]);
  const [baseline, setBaseline] = useState<Record<string, unknown> | null>(null);
  const [anomalies, setAnomalies] = useState<Alert[]>([]);

  useEffect(() => {
    if (!employeeId) return;
    Promise.all([
      api.employee(employeeId),
      api.employeeActivity(employeeId),
      api.employeeBaseline(employeeId),
      api.employeeAnomalies(employeeId),
    ]).then(([e, a, b, an]) => {
      setEmployee(e);
      setActivity(a.slice(-30).reverse());
      setBaseline(b);
      setAnomalies(an);
    });
  }, [employeeId]);

  if (!employee) return <LoadingState label="Loading employee profile…" />;

  const means = (baseline?.feature_means || {}) as Record<string, number>;

  return (
    <div className="space-y-6">
      <div>
        <Link to="/employees" className="text-sm text-soc-accent hover:underline">
          ← Employees
        </Link>
        <h1 className="mt-2 font-display text-2xl font-semibold">{employee.employee_id}</h1>
        <p className="text-sm text-soc-muted">
          {employee.department || "Unknown dept"} · status {employee.behavioral_status}
        </p>
      </div>

      <div className="grid gap-4 md:grid-cols-4">
        <div className="panel p-4">
          <div className="text-xs text-soc-muted">Risk score</div>
          <div className="mt-1 font-mono text-2xl">{employee.risk_score.toFixed(3)}</div>
        </div>
        <div className="panel p-4">
          <div className="text-xs text-soc-muted">Total events</div>
          <div className="mt-1 text-2xl">{employee.total_events}</div>
        </div>
        <div className="panel p-4">
          <div className="text-xs text-soc-muted">Active alerts</div>
          <div className="mt-1 text-2xl">{employee.active_alerts}</div>
        </div>
        <div className="panel p-4">
          <div className="text-xs text-soc-muted">Typical hours</div>
          <div className="mt-1 text-2xl">
            {employee.work_start_hour ?? "—"}–{employee.work_end_hour ?? "—"}
          </div>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="panel p-4">
          <h2 className="mb-3 text-sm font-medium text-soc-muted">Behavioral baseline (means)</h2>
          {Object.keys(means).length === 0 ? (
            <p className="text-sm text-soc-muted">Cold-start or baseline unavailable.</p>
          ) : (
            <div className="max-h-80 space-y-2 overflow-auto text-sm">
              {Object.entries(means)
                .slice(0, 12)
                .map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-3 border-b border-soc-border/50 py-1">
                    <span className="text-soc-muted">{k}</span>
                    <span className="font-mono">{Number(v).toFixed(3)}</span>
                  </div>
                ))}
            </div>
          )}
        </div>
        <div className="panel p-4">
          <h2 className="mb-3 text-sm font-medium text-soc-muted">Historical anomaly alerts</h2>
          <div className="space-y-2">
            {anomalies.length === 0 ? (
              <p className="text-sm text-soc-muted">No alerts for this employee.</p>
            ) : (
              anomalies.map((a) => (
                <Link
                  key={a.alert_id}
                  to={`/alerts/${a.alert_id}`}
                  className="flex items-center justify-between rounded-lg border border-soc-border/60 px-3 py-2 hover:bg-white/[0.03]"
                >
                  <div>
                    <div className="font-mono text-xs text-soc-accent">{a.alert_id}</div>
                    <div className="text-xs text-soc-muted">{a.anomaly_category}</div>
                  </div>
                  <RiskBadge level={a.risk_level} />
                </Link>
              ))
            )}
          </div>
        </div>
      </div>

      <div className="panel overflow-hidden">
        <div className="border-b border-soc-border px-4 py-3 text-sm text-soc-muted">Recent activity</div>
        <table className="min-w-full text-sm">
          <thead className="text-left text-soc-muted">
            <tr>
              <th className="px-4 py-3">Time</th>
              <th className="px-4 py-3">Type</th>
              <th className="px-4 py-3">Resource</th>
              <th className="px-4 py-3">Action</th>
            </tr>
          </thead>
          <tbody>
            {activity.map((e) => (
              <tr key={String(e.event_id)} className="border-t border-soc-border/70">
                <td className="px-4 py-2 font-mono text-xs">{String(e.timestamp)}</td>
                <td className="px-4 py-2">{String(e.event_type)}</td>
                <td className="px-4 py-2 text-soc-muted">{String(e.resource || "—")}</td>
                <td className="px-4 py-2">{String(e.action || "—")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
