"""Backend API smoke tests using FastAPI TestClient."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def client():
    # Lightweight mode: skip heavy bootstrap by injecting a pre-seeded store
    from fastapi.testclient import TestClient
    from backend.app.main import app
    from backend.app.services.platform_store import get_store
    from ml.data.ingestion.synthetic import SyntheticDataGenerator

    store = get_store()
    if not store.bootstrapped:
        gen = SyntheticDataGenerator(num_employees=6, days=3, seed=7)
        paths = gen.save(ROOT / "data" / "synthetic")
        # Minimal bootstrap without training for API auth tests
        store._load_synthetic_events()
        store.model_loaded = False
        store.metrics = {}
        store.bootstrapped = True
        # Seed one fake alert for list endpoints
        store.alerts["ALT-TEST0001"] = {
            "alert_id": "ALT-TEST0001",
            "employee_id": "EMP-001",
            "department": "IT",
            "timestamp": "2026-01-10T12:00:00+00:00",
            "anomaly_score": 0.91,
            "risk_level": "HIGH",
            "detection_model": "HYBRID",
            "anomaly_category": "UNUSUAL_FILE_ACTIVITY",
            "explanation": "Test alert",
            "status": "OPEN",
            "data_mode": "synthetic",
            "contributing_features": [],
            "notes": [],
            "status_history": [],
            "model_scores": {"hybrid": 0.91},
        }

    with TestClient(app) as c:
        yield c


def _token(client) -> str:
    res = client.post(
        "/api/auth/login",
        data={"username": "analyst", "password": "changeme"},
    )
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def test_health(client):
    res = client.get("/api/system/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_login_and_me(client):
    token = _token(client)
    res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 200
    assert res.json()["username"] == "analyst"


def test_overview_and_alerts(client):
    token = _token(client)
    headers = {"Authorization": f"Bearer {token}"}
    ov = client.get("/api/dashboard/overview", headers=headers)
    assert ov.status_code == 200
    assert "monitored_employees" in ov.json()

    alerts = client.get("/api/alerts", headers=headers)
    assert alerts.status_code == 200
    assert alerts.json()["total"] >= 1

    detail = client.get("/api/alerts/ALT-TEST0001", headers=headers)
    assert detail.status_code == 200

    patched = client.patch(
        "/api/alerts/ALT-TEST0001/status",
        headers=headers,
        json={"status": "INVESTIGATING", "note": "looking into it"},
    )
    assert patched.status_code == 200
    assert patched.json()["status"] == "INVESTIGATING"


def test_event_ingest_validation(client):
    token = _token(client)
    headers = {"Authorization": f"Bearer {token}"}
    res = client.post(
        "/api/events/ingest",
        headers=headers,
        json={
            "events": [
                {
                    "timestamp": "2026-01-15T09:15:00Z",
                    "employee_id": "EMP-099",
                    "event_type": "LOGIN",
                    "source": "AUTHENTICATION",
                },
                {
                    "timestamp": "bad",
                    "employee_id": "EMP-099",
                    "event_type": "LOGIN",
                    "source": "AUTHENTICATION",
                },
            ]
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["accepted"] == 1
    assert body["invalid"] == 1
