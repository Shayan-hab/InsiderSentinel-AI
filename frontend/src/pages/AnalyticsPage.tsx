import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../services/api";
import LoadingState from "../components/LoadingState";

export default function AnalyticsPage() {
  const [trends, setTrends] = useState<Array<{ date: string; count: number }>>([]);
  const [categories, setCategories] = useState<Array<{ category: string; count: number }>>([]);
  const [depts, setDepts] = useState<Array<{ department: string; count: number }>>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([api.anomalyTrends(), api.categoryDistribution(), api.departmentAnomalies()])
      .then(([t, c, d]) => {
        setTrends(t);
        setCategories(c);
        setDepts(d);
      })
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <LoadingState label="Loading behavioral analytics…" />;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-semibold">Behavioral Analytics</h1>
        <p className="mt-1 text-sm text-soc-muted">
          Trends across authentication, file, USB, email, and developer activity deviations.
        </p>
      </div>
      <div className="panel p-4">
        <h2 className="mb-3 text-sm text-soc-muted">Behavioral deviation trend</h2>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={trends}>
              <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
              <XAxis dataKey="date" tick={{ fill: "#8ba3c7", fontSize: 11 }} />
              <YAxis tick={{ fill: "#8ba3c7", fontSize: 11 }} />
              <Tooltip contentStyle={{ background: "#111a2e", border: "1px solid #1e2d4a" }} />
              <Line type="monotone" dataKey="count" stroke="#3dd6c6" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="panel p-4">
          <h2 className="mb-3 text-sm text-soc-muted">Activity category anomalies</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={categories} layout="vertical" margin={{ left: 40 }}>
                <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
                <XAxis type="number" tick={{ fill: "#8ba3c7", fontSize: 11 }} />
                <YAxis type="category" dataKey="category" width={140} tick={{ fill: "#8ba3c7", fontSize: 10 }} />
                <Tooltip contentStyle={{ background: "#111a2e", border: "1px solid #1e2d4a" }} />
                <Bar dataKey="count" fill="#f0b429" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="panel p-4">
          <h2 className="mb-3 text-sm text-soc-muted">Department comparison</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={depts}>
                <CartesianGrid stroke="#1e2d4a" strokeDasharray="3 3" />
                <XAxis dataKey="department" tick={{ fill: "#8ba3c7", fontSize: 11 }} />
                <YAxis tick={{ fill: "#8ba3c7", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#111a2e", border: "1px solid #1e2d4a" }} />
                <Bar dataKey="count" fill="#3dd6c6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
