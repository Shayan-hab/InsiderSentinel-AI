"""Request/response schemas for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class LoginRequest(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    username: str
    email: str
    role: str


class OverviewResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    data_mode: str
    monitored_employees: int
    total_events: int
    total_anomalies: int
    high_risk_alerts: int
    critical_alerts: int
    under_investigation: int
    model_stats: dict[str, Any] = Field(default_factory=dict)
    recent_activities: list[dict[str, Any]] = Field(default_factory=list)
    disclaimer: Optional[str] = None


class EmployeeOut(BaseModel):
    employee_id: str
    department: Optional[str] = None
    total_events: int = 0
    risk_score: float = 0.0
    last_activity: Optional[str] = None
    behavioral_status: str = "NORMAL"
    active_alerts: int = 0


class AlertOut(BaseModel):
    model_config = {"protected_namespaces": ()}

    alert_id: str
    employee_id: str
    department: Optional[str] = None
    timestamp: str
    anomaly_score: float
    risk_level: str
    detection_model: str
    anomaly_category: str
    status: str
    explanation: str
    data_mode: str = "synthetic"
    contributing_features: list[dict[str, Any]] = Field(default_factory=list)
    model_scores: dict[str, float] = Field(default_factory=dict)
    notes: list[dict[str, Any]] = Field(default_factory=list)
    status_history: list[dict[str, Any]] = Field(default_factory=list)
    explanation_detail: Optional[dict[str, Any]] = None


class AlertStatusUpdate(BaseModel):
    status: str
    note: Optional[str] = None


class AlertNoteCreate(BaseModel):
    note: str


class InvestigationCreate(BaseModel):
    alert_id: str
    note: Optional[str] = None


class InvestigationOut(BaseModel):
    investigation_id: str
    alert_id: str
    employee_id: str
    status: str
    notes: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str
    updated_at: str


class PredictRequest(BaseModel):
    events: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    data_mode: str
    services: dict[str, Any]
    timestamp: str


class PaginatedAlerts(BaseModel):
    items: list[AlertOut]
    total: int
    page: int
    page_size: int


class PaginatedEmployees(BaseModel):
    items: list[EmployeeOut]
    total: int
    page: int
    page_size: int
