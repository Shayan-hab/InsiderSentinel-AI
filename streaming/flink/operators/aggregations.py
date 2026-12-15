"""Behavioral aggregation operators used by Flink jobs and simulation mode."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Optional


AFTER_HOURS_START = 18
AFTER_HOURS_END = 8


def _parse_ts(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def is_after_hours(ts: datetime) -> bool:
    hour = ts.hour
    return hour >= AFTER_HOURS_START or hour < AFTER_HOURS_END


@dataclass
class EmployeeWindowAgg:
    employee_id: str
    window_start: datetime
    window_end: datetime
    login_attempts: int = 0
    failed_logins: int = 0
    file_downloads: int = 0
    files_accessed: int = 0
    usb_connections: int = 0
    outbound_emails: int = 0
    external_emails: int = 0
    git_events: int = 0
    after_hours_events: int = 0
    privilege_changes: int = 0
    total_events: int = 0
    event_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "employee_id": self.employee_id,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "login_attempts": self.login_attempts,
            "failed_logins": self.failed_logins,
            "file_downloads": self.file_downloads,
            "files_accessed": self.files_accessed,
            "usb_connections": self.usb_connections,
            "outbound_emails": self.outbound_emails,
            "external_emails": self.external_emails,
            "git_events": self.git_events,
            "after_hours_events": self.after_hours_events,
            "privilege_changes": self.privilege_changes,
            "total_events": self.total_events,
            "event_ids": self.event_ids,
        }


def aggregate_events(
    events: Iterable[dict[str, Any]],
    window_minutes: int = 15,
) -> list[EmployeeWindowAgg]:
    """Tumbling-window aggregation by employee (pure Python; used by simulation & Flink map)."""
    buckets: dict[tuple[str, datetime], EmployeeWindowAgg] = {}

    for event in events:
        emp = str(event.get("employee_id", "UNKNOWN"))
        ts = _parse_ts(event["timestamp"])
        # Floor to window
        minute_bucket = (ts.minute // window_minutes) * window_minutes
        window_start = ts.replace(minute=minute_bucket, second=0, microsecond=0)
        from datetime import timedelta

        window_end = window_start + timedelta(minutes=window_minutes)
        key = (emp, window_start)
        if key not in buckets:
            buckets[key] = EmployeeWindowAgg(emp, window_start, window_end)
        agg = buckets[key]
        et = str(event.get("event_type", "")).upper()
        agg.total_events += 1
        if event.get("event_id"):
            agg.event_ids.append(str(event["event_id"]))
        if et in {"LOGIN", "LOGON"}:
            agg.login_attempts += 1
        if et == "FAILED_LOGIN":
            agg.failed_logins += 1
            agg.login_attempts += 1
        if "FILE" in et:
            agg.files_accessed += 1
        if et in {"FILE_DOWNLOAD", "FILE_COPY"}:
            agg.file_downloads += 1
        if "USB" in et:
            agg.usb_connections += 1
        if "EMAIL" in et:
            agg.outbound_emails += 1
            resource = str(event.get("resource", ""))
            meta = event.get("metadata") or {}
            if meta.get("external") or ("@" in resource and "acme-corp.local" not in resource):
                agg.external_emails += 1
        if "GIT" in et:
            agg.git_events += 1
        if et == "PRIVILEGE_CHANGE":
            agg.privilege_changes += 1
        if is_after_hours(ts):
            agg.after_hours_events += 1

    return sorted(buckets.values(), key=lambda a: (a.employee_id, a.window_start))
