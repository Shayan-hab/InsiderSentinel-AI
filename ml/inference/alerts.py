"""Risk scoring and structured security alert generation."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from ml.data.ingestion.schema import RiskLevel
from ml.explainability.shap_explainer import ExplanationResult

logger = logging.getLogger(__name__)


class RiskScorer:
    def __init__(
        self,
        low: float = 0.40,
        medium: float = 0.60,
        high: float = 0.80,
        critical: float = 0.92,
    ) -> None:
        self.low = low
        self.medium = medium
        self.high = high
        self.critical = critical

    def risk_level(self, anomaly_score: float) -> RiskLevel:
        if anomaly_score >= self.critical:
            return RiskLevel.CRITICAL
        if anomaly_score >= self.high:
            return RiskLevel.HIGH
        if anomaly_score >= self.medium:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW


class AlertEngine:
    def __init__(self, risk_scorer: Optional[RiskScorer] = None) -> None:
        self.risk_scorer = risk_scorer or RiskScorer()

    def create_alert(
        self,
        employee_id: str,
        anomaly_score: float,
        detection_model: str,
        anomaly_category: str,
        explanation: Optional[ExplanationResult] = None,
        contributing_features: Optional[list[dict[str, Any]]] = None,
        related_event_ids: Optional[list[str]] = None,
        timestamp: Optional[datetime] = None,
        department: Optional[str] = None,
        window_end: Optional[str] = None,
        data_mode: str = "synthetic",
        model_scores: Optional[dict[str, float]] = None,
    ) -> dict[str, Any]:
        risk = self.risk_scorer.risk_level(anomaly_score)
        contrib = contributing_features
        if contrib is None and explanation is not None:
            contrib = explanation.top_positive
        text = (
            explanation.human_summary
            if explanation
            else (
                f"Employee {employee_id} activity produced anomaly score {anomaly_score:.2f}. "
                "Investigate behavioral deviations; this does not prove malicious intent."
            )
        )
        alert = {
            "alert_id": f"ALT-{uuid4().hex[:10].upper()}",
            "employee_id": employee_id,
            "department": department,
            "timestamp": (timestamp or datetime.now(timezone.utc)).isoformat(),
            "window_end": window_end,
            "anomaly_score": float(anomaly_score),
            "risk_level": risk.value,
            "detection_model": detection_model,
            "anomaly_category": anomaly_category,
            "contributing_features": contrib or [],
            "explanation": text,
            "explanation_detail": explanation.to_dict() if explanation else None,
            "related_event_ids": related_event_ids or [],
            "model_scores": model_scores or {},
            "status": "OPEN",
            "data_mode": data_mode,
            "notes": [],
            "status_history": [
                {
                    "status": "OPEN",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "actor": "system",
                    "note": "Alert created by detection engine",
                }
            ],
        }
        logger.info(
            "Created alert %s employee=%s risk=%s score=%.3f",
            alert["alert_id"],
            employee_id,
            risk.value,
            anomaly_score,
        )
        return alert
