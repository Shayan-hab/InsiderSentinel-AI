import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../services/api";
import type { Employee } from "../types";
import LoadingState from "../components/LoadingState";

export default function EmployeesPage() {
  const [items, setItems] = useState<Employee[]>([]);
  const [q, setQ] = useState("");
  const [loading, setLoading] = useState(true);

  const load = (query = q) => {
    setLoading(true);
    api
      .employees(`q=${encodeURIComponent(query)}&page=1&page_size=50`)
      .then((res) => setItems(res.items))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load("");
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-semibold">Employee Monitoring</h1>
        <p className="mt-1 text-sm text-soc-muted">Behavioral risk posture across monitored identities.</p>
      </div>
      <div className="flex gap-3">
        <input
          className="w-full max-w-md rounded-lg border border-soc-border bg-soc-panel px-3 py-2 text-sm outline-none focus:border-soc-accent"
          placeholder="Search employee ID…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && load()}
        />
        <button onClick={() => load()} className="rounded-lg bg-soc-accent px-4 py-2 text-sm font-medium text-soc-bg">
          Search
        </button>
      </div>
      {loading ? (
        <LoadingState />
      ) : (
        <div className="panel overflow-hidden">
          <table className="min-w-full text-sm">
            <thead className="text-left text-soc-muted">
              <tr>
                <th className="px-4 py-3">Employee</th>
                <th className="px-4 py-3">Department</th>
                <th className="px-4 py-3">Events</th>
                <th className="px-4 py-3">Risk score</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Alerts</th>
                <th className="px-4 py-3">Last activity</th>
              </tr>
            </thead>
            <tbody>
              {items.map((e) => (
                <tr key={e.employee_id} className="border-t border-soc-border/70 hover:bg-white/[0.02]">
                  <td className="px-4 py-3">
                    <Link className="font-mono text-soc-accent hover:underline" to={`/employees/${e.employee_id}`}>
                      {e.employee_id}
                    </Link>
                  </td>
                  <td className="px-4 py-3">{e.department || "—"}</td>
                  <td className="px-4 py-3">{e.total_events}</td>
                  <td className="px-4 py-3 font-mono">{e.risk_score.toFixed(3)}</td>
                  <td className="px-4 py-3">
                    <span className="chip bg-white/5 text-soc-muted">{e.behavioral_status}</span>
                  </td>
                  <td className="px-4 py-3">{e.active_alerts}</td>
                  <td className="px-4 py-3 text-xs text-soc-muted">{e.last_activity || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
