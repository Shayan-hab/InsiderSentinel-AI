export interface Overview {
  data_mode: string;
  monitored_employees: number;
  total_events: number;
  total_anomalies: number;
  high_risk_alerts: number;
  critical_alerts: number;
  under_investigation: number;
  model_stats: Record<string, unknown>;
  recent_activities: Alert[];
  disclaimer?: string | null;
}

export interface Employee {
  employee_id: string;
  department?: string | null;
  total_events: number;
  risk_score: number;
  last_activity?: string | null;
  behavioral_status: string;
  active_alerts: number;
  work_start_hour?: number;
  work_end_hour?: number;
  scenario?: string | null;
}

export interface Alert {
  alert_id: string;
  employee_id: string;
  department?: string | null;
  timestamp: string;
  anomaly_score: number;
  risk_level: string;
  detection_model: string;
  anomaly_category: string;
  status: string;
  explanation: string;
  data_mode?: string;
  contributing_features?: Array<Record<string, unknown>>;
  model_scores?: Record<string, number>;
  notes?: Array<Record<string, unknown>>;
  status_history?: Array<Record<string, unknown>>;
  explanation_detail?: Record<string, unknown> | null;
  timeline?: Array<Record<string, unknown>>;
  baseline?: Record<string, unknown> | null;
  employee?: Employee | null;
}

export interface Paginated<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

export interface UserInfo {
  username: string;
  email: string;
  role: string;
}
