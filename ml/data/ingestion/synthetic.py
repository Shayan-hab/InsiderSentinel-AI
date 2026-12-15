"""Synthetic enterprise activity generator for demonstration mode.

Generates realistic but clearly labeled synthetic events. Anomalous employees
produce correlated behavioral deviations that flow through the same
preprocessing and inference pipeline as CERT data.

Never present synthetic results as real-world detection performance.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from ml.data.ingestion.schema import EventSource, EventType, UnifiedEvent

logger = logging.getLogger(__name__)

DEPARTMENTS = ["IT", "Finance", "HR", "Engineering", "Sales", "Legal", "Operations", "R&D"]
SENSITIVE_PATHS = [
    "/secure/payroll.xlsx",
    "/secure/customer_pii.csv",
    "/secure/source_code/core",
    "/secure/mergers/deal_room",
    "/secure/hr/compensation.xlsx",
    "/secure/infra/credentials.txt",
]
NORMAL_PATHS = [
    "/docs/handbook.pdf",
    "/share/meeting_notes.docx",
    "/share/templates/report.xlsx",
    "/wiki/onboarding.md",
    "/projects/status.pptx",
]
EXTERNAL_DOMAINS = ["gmail.com", "yahoo.com", "competitor-corp.com", "dropmail.net"]
INTERNAL_DOMAIN = "acme-corp.local"
REPOS = ["platform-api", "web-frontend", "data-pipelines", "infra-terraform", "ml-models"]


@dataclass
class EmployeeProfile:
    employee_id: str
    department: str
    is_anomalous: bool
    work_start_hour: int
    work_end_hour: int
    scenario: Optional[str] = None  # data_exfil | credential_abuse | sabotage | None


class SyntheticDataGenerator:
    """Generate multi-day synthetic UEBA activity for demo and testing."""

    def __init__(
        self,
        num_employees: int = 50,
        days: int = 30,
        anomaly_ratio: float = 0.12,
        seed: int = 42,
        start_date: Optional[datetime] = None,
    ) -> None:
        self.num_employees = num_employees
        self.days = days
        self.anomaly_ratio = anomaly_ratio
        self.rng = random.Random(seed)
        self.start_date = start_date or datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.profiles: list[EmployeeProfile] = []

    def build_profiles(self) -> list[EmployeeProfile]:
        n_anom = max(1, int(self.num_employees * self.anomaly_ratio))
        anomalous_idxs = set(self.rng.sample(range(self.num_employees), n_anom))
        scenarios = ["data_exfil", "credential_abuse", "sabotage"]
        profiles: list[EmployeeProfile] = []
        for i in range(self.num_employees):
            dept = self.rng.choice(DEPARTMENTS)
            # Shift workers: some employees naturally work evenings
            if self.rng.random() < 0.1:
                start_h, end_h = 14, 22
            else:
                start_h = self.rng.randint(7, 9)
                end_h = self.rng.randint(16, 19)
            is_anom = i in anomalous_idxs
            scenario = self.rng.choice(scenarios) if is_anom else None
            profiles.append(
                EmployeeProfile(
                    employee_id=f"EMP-{i+1:03d}",
                    department=dept,
                    is_anomalous=is_anom,
                    work_start_hour=start_h,
                    work_end_hour=end_h,
                    scenario=scenario,
                )
            )
        self.profiles = profiles
        return profiles

    def _ts(self, day_offset: int, hour: int, minute: int = 0) -> datetime:
        return self.start_date + timedelta(days=day_offset, hours=hour, minutes=minute)

    def _jitter_minute(self) -> int:
        return self.rng.randint(0, 59)

    def _make_event(
        self,
        profile: EmployeeProfile,
        ts: datetime,
        event_type: EventType,
        resource: Optional[str] = None,
        action: Optional[str] = None,
        device_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        is_malicious: bool = False,
    ) -> UnifiedEvent:
        return UnifiedEvent(
            event_id=f"SYN-{uuid4().hex[:12].upper()}",
            timestamp=ts,
            employee_id=profile.employee_id,
            department=profile.department,
            event_type=event_type,
            resource=resource,
            action=action or event_type.value,
            device_id=device_id or f"PC-{profile.employee_id}",
            ip_address=f"10.{self.rng.randint(0, 3)}.{self.rng.randint(1, 254)}.{self.rng.randint(1, 254)}",
            source=EventSource.SYNTHETIC,
            metadata=metadata or {},
            data_mode="synthetic",
            is_malicious=is_malicious if profile.is_anomalous else False,
            scenario_id=profile.scenario if is_malicious else None,
        )

    def _normal_day(self, profile: EmployeeProfile, day: int) -> list[UnifiedEvent]:
        events: list[UnifiedEvent] = []
        # Skip weekends for most employees
        date = self.start_date + timedelta(days=day)
        if date.weekday() >= 5 and self.rng.random() < 0.85:
            return events

        login_h = profile.work_start_hour + self.rng.choice([0, 0, 0, 1])
        events.append(
            self._make_event(
                profile,
                self._ts(day, login_h, self._jitter_minute()),
                EventType.LOGIN,
                resource=f"PC-{profile.employee_id}",
            )
        )

        # File access
        for _ in range(self.rng.randint(2, 8)):
            hour = self.rng.randint(profile.work_start_hour, max(profile.work_start_hour, profile.work_end_hour - 1))
            events.append(
                self._make_event(
                    profile,
                    self._ts(day, hour, self._jitter_minute()),
                    EventType.FILE_ACCESS,
                    resource=self.rng.choice(NORMAL_PATHS),
                )
            )

        # Occasional email
        for _ in range(self.rng.randint(0, 4)):
            hour = self.rng.randint(profile.work_start_hour, max(profile.work_start_hour, profile.work_end_hour - 1))
            recipient = f"colleague{self.rng.randint(1, 40)}@{INTERNAL_DOMAIN}"
            events.append(
                self._make_event(
                    profile,
                    self._ts(day, hour, self._jitter_minute()),
                    EventType.EMAIL_SEND,
                    resource=recipient,
                    metadata={"attachment_count": self.rng.randint(0, 1), "external": False},
                )
            )

        # Developer activity for Engineering / IT / R&D
        if profile.department in {"Engineering", "IT", "R&D"}:
            for _ in range(self.rng.randint(1, 5)):
                hour = self.rng.randint(profile.work_start_hour, max(profile.work_start_hour, profile.work_end_hour - 1))
                etype = self.rng.choice([EventType.GIT_PULL, EventType.GIT_PUSH, EventType.GIT_CLONE])
                events.append(
                    self._make_event(
                        profile,
                        self._ts(day, hour, self._jitter_minute()),
                        etype,
                        resource=self.rng.choice(REPOS),
                    )
                )

        # Rare USB during normal hours
        if self.rng.random() < 0.08:
            hour = self.rng.randint(profile.work_start_hour, max(profile.work_start_hour, profile.work_end_hour - 1))
            events.append(
                self._make_event(
                    profile,
                    self._ts(day, hour, self._jitter_minute()),
                    EventType.USB_CONNECT,
                    resource="USB-MASS-STORAGE",
                )
            )

        # App access
        for _ in range(self.rng.randint(1, 3)):
            hour = self.rng.randint(profile.work_start_hour, max(profile.work_start_hour, profile.work_end_hour - 1))
            events.append(
                self._make_event(
                    profile,
                    self._ts(day, hour, self._jitter_minute()),
                    EventType.APP_ACCESS,
                    resource=self.rng.choice(["Slack", "Jira", "Confluence", "Outlook", "ERP"]),
                )
            )

        logout_h = min(23, profile.work_end_hour + self.rng.choice([0, 0, 1]))
        events.append(
            self._make_event(
                profile,
                self._ts(day, logout_h, self._jitter_minute()),
                EventType.LOGOUT,
                resource=f"PC-{profile.employee_id}",
            )
        )
        return events

    def _anomalous_burst(self, profile: EmployeeProfile, day: int) -> list[UnifiedEvent]:
        """Inject correlated suspicious activity for anomalous employees late in the period."""
        events: list[UnifiedEvent] = []
        scenario = profile.scenario or "data_exfil"

        if scenario == "data_exfil":
            # After-hours sensitive file access + USB + external email
            for _ in range(self.rng.randint(8, 15)):
                hour = self.rng.choice([0, 1, 2, 22, 23])
                events.append(
                    self._make_event(
                        profile,
                        self._ts(day, hour, self._jitter_minute()),
                        EventType.FILE_DOWNLOAD,
                        resource=self.rng.choice(SENSITIVE_PATHS),
                        is_malicious=True,
                        metadata={"bulk": True, "sensitive": True},
                    )
                )
            events.append(
                self._make_event(
                    profile,
                    self._ts(day, 23, self._jitter_minute()),
                    EventType.USB_CONNECT,
                    resource="USB-MASS-STORAGE",
                    is_malicious=True,
                    metadata={"files_transferred": self.rng.randint(20, 80)},
                )
            )
            events.append(
                self._make_event(
                    profile,
                    self._ts(day, 23, self._jitter_minute()),
                    EventType.USB_TRANSFER,
                    resource="USB-MASS-STORAGE",
                    is_malicious=True,
                    metadata={"bytes": self.rng.randint(50_000_000, 500_000_000)},
                )
            )
            for _ in range(self.rng.randint(3, 6)):
                domain = self.rng.choice(EXTERNAL_DOMAINS)
                events.append(
                    self._make_event(
                        profile,
                        self._ts(day, 22, self._jitter_minute()),
                        EventType.EMAIL_SEND,
                        resource=f"dropbox@{domain}",
                        is_malicious=True,
                        metadata={"attachment_count": self.rng.randint(2, 5), "external": True},
                    )
                )

        elif scenario == "credential_abuse":
            for _ in range(self.rng.randint(10, 20)):
                hour = self.rng.randint(0, 5)
                events.append(
                    self._make_event(
                        profile,
                        self._ts(day, hour, self._jitter_minute()),
                        EventType.FAILED_LOGIN,
                        resource=f"PC-{profile.employee_id}",
                        is_malicious=True,
                    )
                )
            events.append(
                self._make_event(
                    profile,
                    self._ts(day, 3, 30),
                    EventType.LOGIN,
                    resource="PC-ADMIN-JUMPHOST",
                    device_id="PC-ADMIN-JUMPHOST",
                    is_malicious=True,
                    metadata={"unusual_device": True},
                )
            )
            events.append(
                self._make_event(
                    profile,
                    self._ts(day, 3, 45),
                    EventType.PRIVILEGE_CHANGE,
                    resource="DOMAIN-ADMIN",
                    is_malicious=True,
                )
            )

        else:  # sabotage
            for repo in REPOS:
                events.append(
                    self._make_event(
                        profile,
                        self._ts(day, 2, self._jitter_minute()),
                        EventType.GIT_PUSH,
                        resource=repo,
                        is_malicious=True,
                        metadata={"force_push": True, "files_changed": self.rng.randint(40, 120)},
                    )
                )
            for path in SENSITIVE_PATHS[:3]:
                events.append(
                    self._make_event(
                        profile,
                        self._ts(day, 2, self._jitter_minute()),
                        EventType.FILE_DELETE,
                        resource=path,
                        is_malicious=True,
                    )
                )
        return events

    def generate(self) -> list[UnifiedEvent]:
        if not self.profiles:
            self.build_profiles()

        all_events: list[UnifiedEvent] = []
        anomaly_start_day = max(1, int(self.days * 0.7))

        for profile in self.profiles:
            for day in range(self.days):
                all_events.extend(self._normal_day(profile, day))
                if profile.is_anomalous and day >= anomaly_start_day and self.rng.random() < 0.45:
                    all_events.extend(self._anomalous_burst(profile, day))

        all_events.sort(key=lambda e: e.timestamp)
        logger.info(
            "Generated %d synthetic events for %d employees (%d anomalous)",
            len(all_events),
            len(self.profiles),
            sum(1 for p in self.profiles if p.is_anomalous),
        )
        return all_events

    def save(self, output_dir: str | Path) -> dict[str, str]:
        """Persist events, profiles, and ground-truth labels for demo mode."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        events = self.generate()

        events_path = output_dir / "events.jsonl"
        with events_path.open("w", encoding="utf-8") as fh:
            for event in events:
                fh.write(json.dumps(event.to_index_doc(), default=str) + "\n")

        profiles_path = output_dir / "profiles.json"
        with profiles_path.open("w", encoding="utf-8") as fh:
            json.dump(
                [
                    {
                        "employee_id": p.employee_id,
                        "department": p.department,
                        "is_anomalous": p.is_anomalous,
                        "work_start_hour": p.work_start_hour,
                        "work_end_hour": p.work_end_hour,
                        "scenario": p.scenario,
                    }
                    for p in self.profiles
                ],
                fh,
                indent=2,
            )

        # Evaluation-only ground truth (employee/day level)
        gt_rows = []
        for event in events:
            if event.is_malicious:
                gt_rows.append(
                    {
                        "employee_id": event.employee_id,
                        "date": event.timestamp.date().isoformat(),
                        "event_id": event.event_id,
                        "scenario_id": event.scenario_id,
                    }
                )
        gt_path = output_dir / "ground_truth.json"
        with gt_path.open("w", encoding="utf-8") as fh:
            json.dump(gt_rows, fh, indent=2)

        meta_path = output_dir / "manifest.json"
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "data_mode": "synthetic",
                    "num_employees": self.num_employees,
                    "days": self.days,
                    "anomaly_ratio": self.anomaly_ratio,
                    "event_count": len(events),
                    "anomalous_employees": [p.employee_id for p in self.profiles if p.is_anomalous],
                    "warning": (
                        "SYNTHETIC DATA — Do not present as real-world detection performance."
                    ),
                },
                fh,
                indent=2,
            )

        logger.info("Saved synthetic dataset to %s", output_dir)
        return {
            "events": str(events_path),
            "profiles": str(profiles_path),
            "ground_truth": str(gt_path),
            "manifest": str(meta_path),
        }

    def load_events(self, path: str | Path) -> list[UnifiedEvent]:
        path = Path(path)
        events: list[UnifiedEvent] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    events.append(UnifiedEvent.model_validate(json.loads(line)))
        return events
