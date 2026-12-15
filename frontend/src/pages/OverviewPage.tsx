import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../services/api";
import type { Overview } from "../types";
import StatCard from "../components/StatCard";
import RiskBadge from "../components/RiskBadge";
import LoadingState from "../components/LoadingState";

const RISK_COLORS: Record<string, string> = {
  LOW: "#34d399",
  MEDIUM: "#fbbf24",
  HIGH: "#fb923c",
  CRITICAL: "#fb7185",
};

export default function OverviewPage() {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [trends, setTrends] = useState<Array<{ date: string; count: number }>>([]);
  const [risks, setRisks] = useState<Array<{ risk_level: string; count: number }>>([]);
  const [categories, setCategories] = useState<Array<{ category: string; count: number }>>([]);
  const [depts, setDepts] = useState<Array<{ department: string; count: number }>>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      api.overview(),
      api.anomalyTrends(),
      api.riskDistribution(),
      api.categoryDistribution(),
      api.departmentAnomalies(),
    ])
      .then(([o, t, r, c, d]) => {
        setOverview(o);
        setTrends(t);
        setRisks(r);
        setCategories(c);
        setDepts(d);
      })
      .catch((e) => setError(String(e.message || e)));
  }, []);

  if (error) return <div className="panel p-6 text-rose-300">{error}</div>;
  if (!overview) return <LoadingState label="Loading security overview…" />;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-display text-2xl font-semibold">Security Overview</h1>
          <p className="mt-1 text-sm text-soc-muted">
            Behavioral anomalies requiring investigation — not automatic proof of intent.
          </p>
        </div>
        <span className="chip bg-amber-500/15 text-amber-200 uppercase tracking-wider">
          {overview.data_mode} mode
        </span>
      </div>

      {overview.disclaimer ? (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-100">
          {overview.disclaimer}
        </div>
      ) : null}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        <StatCard label="Monitored employees" value={overview.monitored_employees} />
        <StatCard label="Events processed" value={overview.total_events.toLocaleString()} />
        <StatCard label="Detected anomalies" value={overview.total_anomalies} accent="text-soc-warn" />
        <StatCard label="High-risk alerts" value={overview.high_risk_alerts} accent="text-orange-300" />
        <StatCard label="Critical alerts" value={overview.critical_alerts} accent="text-rose-300" />
        <StatCard label="Under investigation" value={overview.under_investigation} accent="text-soc-accent" />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="panel p-4">
          <h2 className="mb-3 text-sm font-medium text-soc-muted">Anomalies over time</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={trends}>
                <defs>
                  <linearGradient id="a" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#3dd6c6" stopOpacity={0.4} />
                    <stop offset="100%" stopColor="#3dd6c6" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
                <XAxis dataKey="date" tick={{ fill: "#8ba3c7", fontSize: 11 }} />
                <YAxis tick={{ fill: "#8ba3c7", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#111a2e", border: "1px solid #1e2d4a" }} />
                <Area type="monotone" dataKey="count" stroke="#3dd6c6" fill="url(#a)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel p-4">
          <h2 className="mb-3 text-sm font-medium text-soc-muted">Risk distribution</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={risks} dataKey="count" nameKey="risk_level" outerRadius={90} label>
                  {risks.map((r) => (
                    <Cell key={r.risk_level} fill={RISK_COLORS[r.risk_level] || "#64748b"} />
                  ))}
                </Pie>
                <Tooltip contentStyle={{ background: "#111a2e", border: "1px solid #1e2d4a" }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel p-4">
          <h2 className="mb-3 text-sm font-medium text-soc-muted">Anomalies by category</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={categories}>
                <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
                <XAxis dataKey="category" hide />
                <YAxis tick={{ fill: "#8ba3c7", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#111a2e", border: "1px solid #1e2d4a" }} />
                <Bar dataKey="count" fill="#3dd6c6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel p-4">
          <h2 className="mb-3 text-sm font-medium text-soc-muted">Department anomalies</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={depts}>
                <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
                <XAxis dataKey="department" tick={{ fill: "#8ba3c7", fontSize: 11 }} />
                <YAxis tick={{ fill: "#8ba3c7", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#111a2e", border: "1px solid #1e2d4a" }} />
                <Bar dataKey="count" fill="#f0b429" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="panel overflow-hidden">
        <div className="border-b border-soc-border px-4 py-3 text-sm font-medium text-soc-muted">
          Recent security alerts
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full text-sm">
            <thead className="text-left text-soc-muted">
              <tr>
                <th className="px-4 py-3">Alert</th>
                <th className="px-4 py-3">Employee</th>
                <th className="px-4 py-3">Risk</th>
                <th className="px-4 py-3">Score</th>
                <th className="px-4 py-3">Category</th>
              </tr>
            </thead>
            <tbody>
              {overview.recent_activities.map((a) => (
                <tr key={a.alert_id} className="border-t border-soc-border/70 hover:bg-white/[0.02]">
                  <td className="px-4 py-3 font-mono text-xs">
                    <Link className="text-soc-accent hover:underline" to={`/alerts/${a.alert_id}`}>
                      {a.alert_id}
                    </Link>
                  </td>
                  <td className="px-4 py-3">{a.employee_id}</td>
                  <td className="px-4 py-3">
                    <RiskBadge level={a.risk_level} />
                  </td>
                  <td className="px-4 py-3 font-mono">{a.anomaly_score.toFixed(3)}</td>
                  <td className="px-4 py-3 text-soc-muted">{a.anomaly_category}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
