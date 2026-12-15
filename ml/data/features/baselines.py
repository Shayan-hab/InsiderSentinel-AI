"""Employee behavioral baseline management with cold-start handling."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml.data.features.behavioral import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


@dataclass
class EmployeeBaseline:
    employee_id: str
    department: Optional[str]
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    typical_login_hours: list[int]
    event_count: int
    reliable: bool
    cold_start: bool
    updated_at: Optional[str] = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "employee_id": self.employee_id,
            "department": self.department,
            "feature_means": self.feature_means,
            "feature_stds": self.feature_stds,
            "typical_login_hours": self.typical_login_hours,
            "event_count": self.event_count,
            "reliable": self.reliable,
            "cold_start": self.cold_start,
            "updated_at": self.updated_at,
            "notes": self.notes,
        }


class BaselineManager:
    """Create and update employee-specific behavioral baselines."""

    def __init__(self, min_events: int = 50, min_windows: int = 5) -> None:
        self.min_events = min_events
        self.min_windows = min_windows
        self.baselines: dict[str, EmployeeBaseline] = {}
        self.department_priors: dict[str, dict[str, float]] = {}

    def fit_from_events(self, events_df: pd.DataFrame) -> dict[str, EmployeeBaseline]:
        """Build baselines from historical events (training period only)."""
        if events_df.empty:
            return {}

        # Department priors for cold-start
        if "department" in events_df.columns:
            for dept, ddf in events_df.groupby("department"):
                self.department_priors[str(dept)] = {
                    "login_hour_mean": float(ddf["hour"].mean()) if "hour" in ddf.columns else 9.0,
                    "activity_frequency": float(len(ddf) / max(ddf["employee_id"].nunique(), 1)),
                }

        for employee_id, edf in events_df.groupby("employee_id"):
            dept = None
            if "department" in edf.columns and len(edf["department"].dropna()):
                dept = str(edf["department"].mode().iloc[0])
            event_count = len(edf)
            cold = event_count < self.min_events
            notes = []
            if cold:
                notes.append(
                    f"Cold-start: only {event_count} events (< {self.min_events}). "
                    "Using department priors where available."
                )

            login_hours = []
            if "event_type" in edf.columns and "hour" in edf.columns:
                login_hours = (
                    edf.loc[edf["event_type"].astype(str).str.upper().isin(["LOGIN", "LOGON"]), "hour"]
                    .astype(int)
                    .tolist()
                )
            typical = sorted(set(login_hours))[:8] if login_hours else [9, 10, 11, 14, 15, 16]

            means = {col: 0.0 for col in FEATURE_COLUMNS}
            stds = {col: 1.0 for col in FEATURE_COLUMNS}
            # Simple activity stats as baseline seeds
            means["activity_frequency"] = float(event_count)
            means["login_frequency"] = float(
                edf["event_type"].astype(str).str.upper().isin(["LOGIN", "LOGON"]).sum()
            ) if "event_type" in edf.columns else 0.0
            means["login_hour_mean"] = float(np.mean(login_hours)) if login_hours else 9.0

            if cold and dept and dept in self.department_priors:
                for k, v in self.department_priors[dept].items():
                    if k in means:
                        means[k] = v
                notes.append(f"Applied department prior for {dept}.")

            self.baselines[str(employee_id)] = EmployeeBaseline(
                employee_id=str(employee_id),
                department=dept,
                feature_means=means,
                feature_stds=stds,
                typical_login_hours=typical,
                event_count=event_count,
                reliable=not cold,
                cold_start=cold,
                updated_at=pd.Timestamp.utcnow().isoformat(),
                notes=notes,
            )

        logger.info("Built baselines for %d employees", len(self.baselines))
        return self.baselines

    def update_from_features(self, feature_df: pd.DataFrame, alpha: float = 0.1) -> None:
        """Exponentially update baselines from new feature windows (careful adaptation)."""
        if feature_df.empty:
            return
        for employee_id, fdf in feature_df.groupby("employee_id"):
            emp = str(employee_id)
            if emp not in self.baselines:
                means = {col: float(fdf[col].mean()) if col in fdf.columns else 0.0 for col in FEATURE_COLUMNS}
                stds = {
                    col: float(fdf[col].std()) if col in fdf.columns and len(fdf) > 1 else 1.0
                    for col in FEATURE_COLUMNS
                }
                self.baselines[emp] = EmployeeBaseline(
                    employee_id=emp,
                    department=None,
                    feature_means=means,
                    feature_stds={k: max(v, 1e-3) for k, v in stds.items()},
                    typical_login_hours=[9, 10, 11, 14, 15, 16],
                    event_count=len(fdf),
                    reliable=len(fdf) >= self.min_windows,
                    cold_start=len(fdf) < self.min_windows,
                    updated_at=pd.Timestamp.utcnow().isoformat(),
                    notes=["Created from feature windows."],
                )
                continue

            bl = self.baselines[emp]
            for col in FEATURE_COLUMNS:
                if col not in fdf.columns:
                    continue
                new_mean = float(fdf[col].mean())
                bl.feature_means[col] = (1 - alpha) * bl.feature_means.get(col, 0.0) + alpha * new_mean
                new_std = float(fdf[col].std()) if len(fdf) > 1 else bl.feature_stds.get(col, 1.0)
                bl.feature_stds[col] = max(
                    (1 - alpha) * bl.feature_stds.get(col, 1.0) + alpha * new_std,
                    1e-3,
                )
            bl.event_count += len(fdf)
            bl.cold_start = bl.event_count < self.min_events
            bl.reliable = not bl.cold_start
            bl.updated_at = pd.Timestamp.utcnow().isoformat()

    def deviation_vector(self, employee_id: str, features: dict[str, float]) -> dict[str, float]:
        bl = self.baselines.get(employee_id)
        if not bl:
            return {k: 0.0 for k in FEATURE_COLUMNS}
        out = {}
        for col in FEATURE_COLUMNS:
            mu = bl.feature_means.get(col, 0.0)
            sigma = bl.feature_stds.get(col, 1.0)
            out[col] = abs(features.get(col, 0.0) - mu) / (sigma + 1e-6)
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {eid: bl.to_dict() for eid, bl in self.baselines.items()}
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    def load(self, path: str | Path) -> None:
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self.baselines = {
            eid: EmployeeBaseline(**data) for eid, data in payload.items()
        }
