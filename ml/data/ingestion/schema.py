"""Unified event schema for InsiderSentinel-AI.

All source adapters (CERT, synthetic, JSON/CSV ingest) map into UnifiedEvent.
Ground-truth labels are stored separately and never used as model input features.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


class EventSource(str, Enum):
    AUTHENTICATION = "AUTHENTICATION"
    FILE_SYSTEM = "FILE_SYSTEM"
    USB_DEVICE = "USB_DEVICE"
    EMAIL = "EMAIL"
    HTTP = "HTTP"
    DEVELOPER = "DEVELOPER"
    APPLICATION = "APPLICATION"
    PRIVILEGE = "PRIVILEGE"
    CERT_LOGON = "CERT_LOGON"
    CERT_DEVICE = "CERT_DEVICE"
    CERT_FILE = "CERT_FILE"
    CERT_EMAIL = "CERT_EMAIL"
    CERT_HTTP = "CERT_HTTP"
    SYNTHETIC = "SYNTHETIC"


class EventType(str, Enum):
    LOGIN = "LOGIN"
    LOGOUT = "LOGOUT"
    FAILED_LOGIN = "FAILED_LOGIN"
    FILE_ACCESS = "FILE_ACCESS"
    FILE_DOWNLOAD = "FILE_DOWNLOAD"
    FILE_UPLOAD = "FILE_UPLOAD"
    FILE_COPY = "FILE_COPY"
    FILE_DELETE = "FILE_DELETE"
    USB_CONNECT = "USB_CONNECT"
    USB_DISCONNECT = "USB_DISCONNECT"
    USB_TRANSFER = "USB_TRANSFER"
    EMAIL_SEND = "EMAIL_SEND"
    EMAIL_RECEIVE = "EMAIL_RECEIVE"
    HTTP_ACCESS = "HTTP_ACCESS"
    GIT_CLONE = "GIT_CLONE"
    GIT_PUSH = "GIT_PUSH"
    GIT_PULL = "GIT_PULL"
    APP_ACCESS = "APP_ACCESS"
    PRIVILEGE_CHANGE = "PRIVILEGE_CHANGE"
    OTHER = "OTHER"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class UnifiedEvent(BaseModel):
    """Canonical employee activity event used across the platform."""

    event_id: str = Field(default_factory=lambda: f"EVT-{uuid4().hex[:12].upper()}")
    timestamp: datetime
    employee_id: str
    department: Optional[str] = None
    event_type: EventType
    resource: Optional[str] = None
    action: Optional[str] = None
    device_id: Optional[str] = None
    ip_address: Optional[str] = None
    source: EventSource
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Lineage / provenance
    raw_source_file: Optional[str] = None
    data_mode: str = "synthetic"  # synthetic | cert
    # Never feed is_malicious into model features — evaluation only
    is_malicious: Optional[bool] = None
    scenario_id: Optional[str] = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def normalize_timestamp(cls, value: Any) -> datetime:
        if isinstance(value, datetime):
            if value.tzinfo is None:
                return value.replace(tzinfo=timezone.utc)
            return value.astimezone(timezone.utc)
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, tz=timezone.utc)
        if isinstance(value, str):
            cleaned = value.strip().replace(" ", "T")
            if cleaned.endswith("Z"):
                cleaned = cleaned[:-1] + "+00:00"
            try:
                dt = datetime.fromisoformat(cleaned)
            except ValueError as exc:
                raise ValueError(f"Invalid timestamp: {value}") from exc
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        raise ValueError(f"Unsupported timestamp type: {type(value)}")

    @field_validator("employee_id")
    @classmethod
    def employee_id_required(cls, value: str) -> str:
        if not value or not str(value).strip():
            raise ValueError("employee_id is required")
        return str(value).strip()

    @model_validator(mode="after")
    def ensure_action(self) -> "UnifiedEvent":
        if not self.action:
            self.action = self.event_type.value
        return self

    def to_index_doc(self) -> dict[str, Any]:
        """Serialize for Elasticsearch indexing."""
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat(),
            "employee_id": self.employee_id,
            "department": self.department,
            "event_type": self.event_type.value,
            "resource": self.resource,
            "action": self.action,
            "device_id": self.device_id,
            "ip_address": self.ip_address,
            "source": self.source.value,
            "metadata": self.metadata,
            "data_mode": self.data_mode,
            "is_malicious": self.is_malicious,
            "scenario_id": self.scenario_id,
        }


def validate_event(payload: dict[str, Any]) -> UnifiedEvent:
    """Validate and coerce a raw dict into UnifiedEvent."""
    return UnifiedEvent.model_validate(payload)


def event_fingerprint(event: UnifiedEvent) -> str:
    """Deterministic fingerprint for duplicate detection."""
    parts = [
        event.employee_id,
        event.timestamp.isoformat(),
        event.event_type.value,
        event.resource or "",
        event.action or "",
        event.device_id or "",
        event.source.value,
    ]
    return "|".join(parts)
