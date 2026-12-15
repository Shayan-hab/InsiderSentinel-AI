"""Employee-level behavioral feature engineering.

Features use only information available at detection time (no future leakage).
Baselines are employee-specific when sufficient history exists.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "login_frequency",
    "failed_login_frequency",
    "login_hour_mean",
    "weekend_login_frequency",
    "unusual_login_time",
    "unique_devices",
    "files_accessed",
    "sensitive_files_accessed",
    "bulk_download_score",
    "unseen_directory_access",
    "usb_connection_frequency",
    "usb_after_hours",
    "files_transferred",
    "transfer_volume",
    "outbound_email_frequency",
    "external_recipient_frequency",
    "attachment_volume",
    "after_hours_email",
    "repo_access_frequency",
    "unusual_repo_access",
    "git_after_hours",
    "activity_change_score",
    "activity_frequency",
    "baseline_deviation",
    "after_hours_activity",
    "sudden_behavior_change",
    "privilege_change_count",
    "http_access_frequency",
]


class BehavioralFeatureEngineer:
    """Aggregate events into per-employee time-window behavioral feature vectors."""

    SENSITIVE_KEYWORDS = ("secure", "confidential", "payroll", "pii", "credential", "admin", "secret")

    def __init__(
        self,
        window: str = "1h",
        min_baseline_windows: int = 5,
    ) -> None:
        self.window = window
        self.min_baseline_windows = min_baseline_windows
        self.employee_baselines: dict[str, dict[str, float]] = {}
        self.employee_seen_resources: dict[str, set[str]] = {}

    def _is_after_hours(self, hour: int, start: int = 8, end: int = 18) -> bool:
        return hour < start or hour >= end

    def _is_sensitive(self, resource: str) -> bool:
        r = (resource or "").lower()
        return any(k in r for k in self.SENSITIVE_KEYWORDS)

    def build_window_features(
        self,
        df: pd.DataFrame,
        baselines: Optional[dict[str, dict[str, float]]] = None,
    ) -> pd.DataFrame:
        """Create employee × time-window behavioral feature rows.

        Uses expanding personal baselines from prior windows only (no leakage).
        """
        if df.empty:
            return pd.DataFrame(columns=["employee_id", "window_start", "window_end", "is_malicious", *FEATURE_COLUMNS])

        baselines = baselines or {}
        work = df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
        work = work.sort_values(["employee_id", "timestamp"])

        rows: list[dict] = []
        running_baselines: dict[str, dict[str, list[float]]] = {}
        seen_resources: dict[str, set[str]] = {k: set(v) for k, v in self.employee_seen_resources.items()}

        for employee_id, emp_df in work.groupby("employee_id", sort=False):
            emp_df = emp_df.set_index("timestamp").sort_index()
            # Resample into windows
            window_groups = emp_df.groupby(pd.Grouper(freq=self.window))
            prior_activity_counts: list[int] = []

            for window_start, wdf in window_groups:
                if wdf.empty:
                    continue

                hours = wdf["hour"].values if "hour" in wdf.columns else wdf.index.hour.values
                event_types = wdf["event_type"].astype(str).str.upper()
                resources = wdf["resource"].astype(str) if "resource" in wdf.columns else pd.Series([""] * len(wdf))
                devices = wdf["device_id"].astype(str) if "device_id" in wdf.columns else pd.Series([""] * len(wdf))

                login_mask = event_types.isin(["LOGIN", "LOGON"])
                fail_mask = event_types.isin(["FAILED_LOGIN"])
                file_mask = event_types.str.contains("FILE", na=False)
                download_mask = event_types.isin(["FILE_DOWNLOAD", "FILE_COPY"])
                usb_mask = event_types.str.contains("USB", na=False)
                email_mask = event_types.str.contains("EMAIL", na=False)
                git_mask = event_types.str.contains("GIT", na=False)
                priv_mask = event_types.isin(["PRIVILEGE_CHANGE"])
                http_mask = event_types.isin(["HTTP_ACCESS"])

                login_hours = hours[login_mask.values] if login_mask.any() else np.array([])
                after_hours = np.array([self._is_after_hours(int(h)) for h in hours])

                # External email heuristic
                external_email = 0
                attachment_vol = 0.0
                if email_mask.any() and "metadata" not in wdf.columns:
                    if "external" in wdf.columns:
                        external_email = int(wdf.loc[email_mask.values, "external"].sum()) if "external" in wdf else 0
                    if "attachment_count" in wdf.columns:
                        attachment_vol = float(wdf.loc[email_mask.values, "attachment_count"].sum())
                elif email_mask.any() and "attachment_count" in wdf.columns:
                    attachment_vol = float(wdf.loc[email_mask.values, "attachment_count"].fillna(0).sum())
                    # resource domain heuristic
                    email_resources = resources[email_mask.values]
                    external_email = int(sum(1 for r in email_resources if "@" in r and "acme-corp.local" not in r))

                files_transferred = float(wdf["files_transferred"].sum()) if "files_transferred" in wdf.columns else float(usb_mask.sum())
                transfer_volume = float(wdf["bytes"].sum()) if "bytes" in wdf.columns else 0.0

                # Unseen directory / resource access vs history before this window
                emp_seen = seen_resources.setdefault(str(employee_id), set())
                new_resources = [r for r in resources.tolist() if r and r not in emp_seen]
                unseen_count = sum(1 for r in new_resources if self._is_sensitive(r) or r.startswith("/secure"))
                for r in resources.tolist():
                    if r:
                        emp_seen.add(r)

                sensitive_count = int(sum(1 for r in resources.tolist() if self._is_sensitive(r)))

                activity_freq = float(len(wdf))
                prior_mean = float(np.mean(prior_activity_counts)) if prior_activity_counts else activity_freq
                activity_change = abs(activity_freq - prior_mean) / (prior_mean + 1.0)
                sudden_change = float(activity_change > 2.0)

                # Personal baseline deviation (from prior windows only)
                hist = running_baselines.setdefault(str(employee_id), {f: [] for f in FEATURE_COLUMNS})

                feat = {
                    "employee_id": str(employee_id),
                    "window_start": pd.Timestamp(window_start).isoformat(),
                    "window_end": (pd.Timestamp(window_start) + pd.Timedelta(self.window)).isoformat(),
                    "is_malicious": bool(wdf["is_malicious"].any()) if "is_malicious" in wdf.columns else False,
                    "login_frequency": float(login_mask.sum()),
                    "failed_login_frequency": float(fail_mask.sum()),
                    "login_hour_mean": float(login_hours.mean()) if len(login_hours) else float(np.mean(hours) if len(hours) else 12.0),
                    "weekend_login_frequency": float(
                        ((wdf.index.weekday >= 5) & login_mask.values).sum()
                    ),
                    "unusual_login_time": float(
                        sum(1 for h in login_hours if self._is_after_hours(int(h)))
                    ),
                    "unique_devices": float(devices.nunique()),
                    "files_accessed": float(file_mask.sum()),
                    "sensitive_files_accessed": float(sensitive_count),
                    "bulk_download_score": float(download_mask.sum()),
                    "unseen_directory_access": float(unseen_count),
                    "usb_connection_frequency": float(usb_mask.sum()),
                    "usb_after_hours": float((usb_mask.values & after_hours).sum()),
                    "files_transferred": files_transferred,
                    "transfer_volume": transfer_volume,
                    "outbound_email_frequency": float(email_mask.sum()),
                    "external_recipient_frequency": float(external_email),
                    "attachment_volume": attachment_vol,
                    "after_hours_email": float((email_mask.values & after_hours).sum()),
                    "repo_access_frequency": float(git_mask.sum()),
                    "unusual_repo_access": float(git_mask.sum() * sudden_change),
                    "git_after_hours": float((git_mask.values & after_hours).sum()),
                    "activity_change_score": float(activity_change),
                    "activity_frequency": activity_freq,
                    "after_hours_activity": float(after_hours.sum()),
                    "sudden_behavior_change": sudden_change,
                    "privilege_change_count": float(priv_mask.sum()),
                    "http_access_frequency": float(http_mask.sum()),
                }

                # Baseline deviation: mean absolute z vs prior personal means
                deviations = []
                for col in FEATURE_COLUMNS:
                    if col == "baseline_deviation":
                        continue
                    history = hist.get(col, [])
                    if len(history) >= self.min_baseline_windows:
                        mu = float(np.mean(history))
                        sigma = float(np.std(history)) + 1e-6
                        deviations.append(abs(feat[col] - mu) / sigma)
                    elif str(employee_id) in baselines and col in baselines[str(employee_id)]:
                        mu = baselines[str(employee_id)][col]
                        deviations.append(abs(feat[col] - mu) / (abs(mu) + 1.0))
                feat["baseline_deviation"] = float(np.mean(deviations)) if deviations else 0.0

                rows.append(feat)

                # Update running history AFTER computing features (no leakage)
                for col in FEATURE_COLUMNS:
                    hist.setdefault(col, []).append(float(feat[col]))
                prior_activity_counts.append(int(activity_freq))

        feature_df = pd.DataFrame(rows)
        # Persist baselines snapshot
        self.employee_baselines = {
            emp: {col: float(np.mean(vals.get(col, [0.0]))) for col in FEATURE_COLUMNS}
            for emp, vals in running_baselines.items()
        }
        self.employee_seen_resources = seen_resources
        logger.info("Built %d behavioral feature windows", len(feature_df))
        return feature_df

    def feature_matrix(self, feature_df: pd.DataFrame) -> np.ndarray:
        if feature_df.empty:
            return np.zeros((0, len(FEATURE_COLUMNS)), dtype=np.float32)
        return feature_df[FEATURE_COLUMNS].astype(np.float32).fillna(0.0).values
