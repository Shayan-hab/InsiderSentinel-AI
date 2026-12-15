"""Model-agnostic SHAP explanations for anomaly scores.

Strategy:
- Train a lightweight surrogate (GradientBoostingRegressor) that approximates
  hybrid/Isolation Forest anomaly scores from flat behavioral features.
- Apply TreeExplainer (exact for trees) or KernelExplainer when needed.
- Document that neural sequence models are explained via this surrogate
  approximation rather than claiming exact Transformer/LSTM attributions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Optional heavy deps — degrade gracefully if shap/numpy combo is unavailable
try:
    import shap
    from sklearn.ensemble import GradientBoostingRegressor

    SHAP_AVAILABLE = True
except Exception:  # pragma: no cover — ImportError or numpy ABI incompat
    SHAP_AVAILABLE = False
    shap = None  # type: ignore
    GradientBoostingRegressor = None  # type: ignore


FEATURE_FRIENDLY_NAMES = {
    "login_frequency": "Login frequency",
    "failed_login_frequency": "Failed login attempts",
    "login_hour_mean": "Average login hour",
    "weekend_login_frequency": "Weekend logins",
    "unusual_login_time": "Unusual login times",
    "unique_devices": "Unique devices used",
    "files_accessed": "Files accessed",
    "sensitive_files_accessed": "Sensitive file access",
    "bulk_download_score": "Bulk download behavior",
    "unseen_directory_access": "Access to previously unseen directories",
    "usb_connection_frequency": "USB connection frequency",
    "usb_after_hours": "USB activity after hours",
    "files_transferred": "Files transferred via USB",
    "transfer_volume": "USB transfer volume",
    "outbound_email_frequency": "Outbound email frequency",
    "external_recipient_frequency": "External email recipients",
    "attachment_volume": "Email attachment volume",
    "after_hours_email": "After-hours email activity",
    "repo_access_frequency": "Repository access frequency",
    "unusual_repo_access": "Unusual repository access",
    "git_after_hours": "Git activity after hours",
    "activity_change_score": "Activity frequency change",
    "activity_frequency": "Overall activity frequency",
    "baseline_deviation": "Deviation from personal baseline",
    "after_hours_activity": "After-hours activity volume",
    "sudden_behavior_change": "Sudden behavioral change",
    "privilege_change_count": "Privilege change events",
    "http_access_frequency": "HTTP access frequency",
}


@dataclass
class ExplanationResult:
    employee_id: Optional[str]
    anomaly_score: float
    feature_names: list[str]
    shap_values: list[float]
    base_value: float
    top_positive: list[dict[str, Any]]
    top_negative: list[dict[str, Any]]
    human_summary: str
    method: str
    approximation_note: str
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "employee_id": self.employee_id,
            "anomaly_score": self.anomaly_score,
            "feature_names": self.feature_names,
            "shap_values": self.shap_values,
            "base_value": self.base_value,
            "top_positive": self.top_positive,
            "top_negative": self.top_negative,
            "human_summary": self.human_summary,
            "method": self.method,
            "approximation_note": self.approximation_note,
        }


class ShapExplainer:
    def __init__(self, feature_names: list[str], max_background: int = 100) -> None:
        self.feature_names = list(feature_names)
        self.max_background = max_background
        self.surrogate = None
        self.explainer = None
        self.background: Optional[np.ndarray] = None
        self.fitted = False
        self.method = "none"

    def fit_surrogate(
        self,
        X: np.ndarray,
        scores: np.ndarray,
    ) -> None:
        """Fit surrogate regressor to approximate anomaly scores from flat features."""
        if not SHAP_AVAILABLE:
            logger.warning("SHAP/sklearn not available — explainability disabled")
            return
        X = np.asarray(X, dtype=np.float64)
        scores = np.asarray(scores, dtype=np.float64)
        n = min(len(X), len(scores))
        X, scores = X[:n], scores[:n]
        self.surrogate = GradientBoostingRegressor(
            random_state=42,
            max_depth=3,
            n_estimators=80,
        )
        self.surrogate.fit(X, scores)
        idx = np.random.RandomState(42).choice(n, size=min(self.max_background, n), replace=False)
        self.background = X[idx]
        self.explainer = shap.TreeExplainer(self.surrogate)
        self.fitted = True
        self.method = "TreeExplainer+GradientBoostingSurrogate"
        logger.info("SHAP surrogate fitted on %d samples (background=%d)", n, len(self.background))

    def fit_kernel(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        background: np.ndarray,
    ) -> None:
        if not SHAP_AVAILABLE:
            return
        bg = np.asarray(background, dtype=np.float64)
        if len(bg) > self.max_background:
            idx = np.random.RandomState(42).choice(len(bg), self.max_background, replace=False)
            bg = bg[idx]
        self.background = bg
        self.explainer = shap.KernelExplainer(predict_fn, bg)
        self.fitted = True
        self.method = "KernelExplainer"
        logger.info("KernelSHAP explainer ready (background=%d)", len(bg))

    def explain_instance(
        self,
        features: np.ndarray,
        anomaly_score: float,
        employee_id: Optional[str] = None,
        top_k: int = 5,
    ) -> ExplanationResult:
        features = np.asarray(features, dtype=np.float64).reshape(1, -1)
        note = (
            "Explanations approximate anomaly scores via a surrogate model trained to "
            "mimic detector outputs on flat behavioral features. They are not exact "
            "layer-wise attributions for the Transformer/LSTM architectures."
        )

        if not self.fitted or self.explainer is None:
            # Fallback: magnitude-based heuristic clearly labeled as non-SHAP
            vals = features.ravel().tolist()
            names = self.feature_names[: len(vals)]
            order = np.argsort(np.abs(features.ravel()))[::-1]
            top_pos = [
                {
                    "feature": names[i] if i < len(names) else f"f{i}",
                    "friendly_name": FEATURE_FRIENDLY_NAMES.get(names[i], names[i] if i < len(names) else f"f{i}"),
                    "shap_value": float(vals[i]),
                    "feature_value": float(vals[i]),
                }
                for i in order[:top_k]
            ]
            return ExplanationResult(
                employee_id=employee_id,
                anomaly_score=float(anomaly_score),
                feature_names=names,
                shap_values=vals,
                base_value=0.0,
                top_positive=top_pos,
                top_negative=[],
                human_summary="Explainability model not fitted; showing raw feature magnitudes (NOT SHAP).",
                method="fallback_magnitude",
                approximation_note=note + " Fallback used because SHAP explainer was not fitted.",
            )

        shap_values = self.explainer.shap_values(features)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        sv = np.asarray(shap_values).reshape(-1)
        base = float(np.asarray(self.explainer.expected_value).reshape(-1)[0])
        names = self.feature_names[: len(sv)]
        pairs = list(zip(names, sv.tolist(), features.ravel().tolist()))
        pos = sorted([p for p in pairs if p[1] > 0], key=lambda x: x[1], reverse=True)[:top_k]
        neg = sorted([p for p in pairs if p[1] < 0], key=lambda x: x[1])[:top_k]

        def pack(items: list[tuple]) -> list[dict[str, Any]]:
            return [
                {
                    "feature": name,
                    "friendly_name": FEATURE_FRIENDLY_NAMES.get(name, name),
                    "shap_value": float(val),
                    "feature_value": float(fval),
                }
                for name, val, fval in items
            ]

        top_positive = pack(pos)
        top_negative = pack(neg)
        summary = self._human_summary(employee_id, anomaly_score, top_positive)

        return ExplanationResult(
            employee_id=employee_id,
            anomaly_score=float(anomaly_score),
            feature_names=names,
            shap_values=sv.tolist(),
            base_value=base,
            top_positive=top_positive,
            top_negative=top_negative,
            human_summary=summary,
            method=self.method,
            approximation_note=note,
        )

    @staticmethod
    def _human_summary(
        employee_id: Optional[str],
        score: float,
        top_positive: list[dict[str, Any]],
    ) -> str:
        who = employee_id or "Employee"
        if not top_positive:
            return (
                f"{who} received anomaly score {score:.2f}. "
                "Insufficient attribution detail to list contributing indicators. "
                "This does not prove malicious intent."
            )
        indicators = "; ".join(
            f"{t['friendly_name']} (contribution {t['shap_value']:+.3f})" for t in top_positive[:3]
        )
        return (
            f"{who} activity produced anomaly score {score:.2f}. "
            f"Top contributing behavioral indicators: {indicators}. "
            "These deviations require analyst investigation and do not by themselves prove malicious intent."
        )

    def categorize_anomaly(self, top_positive: list[dict[str, Any]]) -> str:
        """Map top features to a coarse anomaly category."""
        if not top_positive:
            return "GENERAL_BEHAVIORAL_DEVIATION"
        joined = " ".join(t["feature"] for t in top_positive).lower()
        if any(k in joined for k in ("usb", "transfer")):
            return "UNUSUAL_USB_ACTIVITY"
        if any(k in joined for k in ("file", "download", "sensitive", "directory")):
            return "UNUSUAL_FILE_ACTIVITY"
        if any(k in joined for k in ("email", "attachment", "external")):
            return "UNUSUAL_EMAIL_ACTIVITY"
        if any(k in joined for k in ("login", "failed", "device")):
            return "UNUSUAL_AUTHENTICATION"
        if any(k in joined for k in ("git", "repo")):
            return "UNUSUAL_DEVELOPER_ACTIVITY"
        if "privilege" in joined:
            return "PRIVILEGE_ANOMALY"
        if any(k in joined for k in ("after_hours", "sudden", "baseline")):
            return "TEMPORAL_BEHAVIOR_DEVIATION"
        return "GENERAL_BEHAVIORAL_DEVIATION"
