"""Machine learning management routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.app.api.dependencies.auth import get_current_user, require_roles
from backend.app.models.entities import User
from backend.app.services.platform_store import get_store
from ml.data.ingestion.schema import UnifiedEvent
from ml.inference.service import InferenceService

router = APIRouter(prefix="/api/ml", tags=["ml"])


class PredictRequest(BaseModel):
    events: list[dict[str, Any]]


@router.get("/models")
def list_models(user: User = Depends(get_current_user)) -> dict:
    store = get_store()
    return {
        "model_loaded": store.model_loaded,
        "last_trained_at": store.last_trained_at,
        "models": ["transformer_autoencoder", "lstm_autoencoder", "isolation_forest", "hybrid"],
        "data_mode": store.data_mode,
    }


@router.get("/performance")
def performance(user: User = Depends(get_current_user)) -> dict:
    store = get_store()
    if not store.metrics:
        return {
            "status": "empty",
            "message": "No evaluation metrics available. Train models first.",
            "data_mode": store.data_mode,
        }
    return {
        "status": "ok",
        "data_mode": store.data_mode,
        "disclaimer": store.metrics.get("warning")
        or (
            "SYNTHETIC evaluation — not real-world performance"
            if store.data_mode == "synthetic"
            else None
        ),
        "metrics": store.metrics,
    }


@router.post("/train")
def train_models(user: User = Depends(require_roles("admin", "analyst"))) -> dict:
    store = get_store()
    store.bootstrap(force_train=True)
    return {
        "status": "trained",
        "last_trained_at": store.last_trained_at,
        "metrics": store.metrics,
        "alert_count": len(store.alerts),
        "disclaimer": "Training complete. Synthetic metrics are not real-world performance.",
    }


@router.post("/predict")
def predict(body: PredictRequest, user: User = Depends(get_current_user)) -> dict:
    store = get_store()
    if not store.model_loaded:
        raise HTTPException(status_code=503, detail="Models not loaded")
    from pathlib import Path
    import json

    from backend.app.core.config import get_settings

    settings = get_settings()
    root = Path(__file__).resolve().parents[4]
    latest = root / settings.ml_checkpoint_dir / "latest.json"
    if not latest.exists():
        raise HTTPException(status_code=503, detail="No checkpoint found")
    with latest.open("r", encoding="utf-8") as fh:
        info = json.load(fh)
    service = InferenceService()
    service.load(info["path"])
    events = [UnifiedEvent.model_validate(e) for e in body.events]
    result = service.score_events(events, generate_alerts=True)
    # Persist new alerts
    for alert in result["alerts"]:
        store.alerts[alert["alert_id"]] = alert
    return {
        "scores": result["scores"],
        "alerts": result["alerts"],
        "threshold": result["threshold"],
        "data_mode": result["data_mode"],
    }


@router.get("/explanations/{alert_id}")
def explanation(alert_id: str, user: User = Depends(get_current_user)) -> dict:
    alert = get_store().get_alert(alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    detail = alert.get("explanation_detail")
    if not detail:
        return {
            "alert_id": alert_id,
            "message": "No SHAP explanation stored for this alert.",
            "explanation": alert.get("explanation"),
        }
    return {"alert_id": alert_id, "explanation": detail}
