import type { Alert, Employee, Overview, Paginated, UserInfo } from "../types";

const API_BASE = import.meta.env.VITE_API_BASE || "";

function authHeaders(): HeadersInit {
  const token = localStorage.getItem("token");
  return token
    ? { Authorization: `Bearer ${token}`, "Content-Type": "application/json" }
    : { "Content-Type": "application/json" };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { ...authHeaders(), ...(init?.headers || {}) },
  });
  if (res.status === 401) {
    localStorage.removeItem("token");
    if (!path.includes("/auth/login")) {
      window.location.href = "/login";
    }
    throw new Error("Unauthorized");
  }
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || res.statusText);
  }
  return res.json() as Promise<T>;
}

export async function login(username: string, password: string): Promise<string> {
  const body = new URLSearchParams();
  body.set("username", username);
  body.set("password", password);
  const res = await fetch(`${API_BASE}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body,
  });
  if (!res.ok) throw new Error("Login failed");
  const data = await res.json();
  localStorage.setItem("token", data.access_token);
  return data.access_token;
}

export const api = {
  me: () => request<UserInfo>("/api/auth/me"),
  overview: () => request<Overview>("/api/dashboard/overview"),
  anomalyTrends: () => request<Array<{ date: string; count: number }>>("/api/dashboard/anomaly-trends"),
  riskDistribution: () => request<Array<{ risk_level: string; count: number }>>("/api/dashboard/risk-distribution"),
  categoryDistribution: () => request<Array<{ category: string; count: number }>>("/api/dashboard/category-distribution"),
  departmentAnomalies: () => request<Array<{ department: string; count: number }>>("/api/dashboard/department-anomalies"),
  employees: (params: string) => request<Paginated<Employee>>(`/api/employees?${params}`),
  employee: (id: string) => request<Employee>(`/api/employees/${id}`),
  employeeActivity: (id: string) => request<Array<Record<string, unknown>>>(`/api/employees/${id}/activity`),
  employeeBaseline: (id: string) => request<Record<string, unknown>>(`/api/employees/${id}/baseline`),
  employeeAnomalies: (id: string) => request<Alert[]>(`/api/employees/${id}/anomalies`),
  alerts: (params: string) => request<Paginated<Alert>>(`/api/alerts?${params}`),
  alert: (id: string) => request<Alert>(`/api/alerts/${id}`),
  updateAlertStatus: (id: string, status: string, note?: string) =>
    request<Alert>(`/api/alerts/${id}/status`, {
      method: "PATCH",
      body: JSON.stringify({ status, note }),
    }),
  addAlertNote: (id: string, note: string) =>
    request<Alert>(`/api/alerts/${id}/notes`, {
      method: "POST",
      body: JSON.stringify({ note }),
    }),
  createInvestigation: (alert_id: string, note?: string) =>
    request(`/api/investigations`, {
      method: "POST",
      body: JSON.stringify({ alert_id, note }),
    }),
  mlPerformance: () => request<Record<string, unknown>>("/api/ml/performance"),
  mlModels: () => request<Record<string, unknown>>("/api/ml/models"),
  systemHealth: () => request<Record<string, unknown>>("/api/system/services"),
};
