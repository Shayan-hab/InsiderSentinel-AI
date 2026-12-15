"""In-process platform store: events, employees, alerts, metrics, demo bootstrap."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from backend.app.core.config import get_settings
from backend.app.services.elasticsearch_client import ElasticsearchService

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]


class PlatformStore:
    """Thread-safe demo store that works without external services."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.lock = threading.RLock()
        self.events: list[dict[str, Any]] = []
        self.employees: dict[str, dict[str, Any]] = {}
        self.alerts: dict[str, dict[str, Any]] = []
        self.alerts = {}
        self.investigations: dict[str, dict[str, Any]] = {}
        self.baselines: dict[str, dict[str, Any]] = {}
        self.scores: list[dict[str, Any]] = []
        self.metrics: dict[str, Any] = {}
        self.features_summary: list[dict[str, Any]] = []
        self.data_mode = self.settings.data_mode
        self.model_loaded = False
        self.last_trained_at: Optional[str] = None
        self.last_event_at: Optional[str] = None
        self.ws_subscribers: list = []
        self.es = ElasticsearchService()
        self.bootstrapped = False

    def bootstrap(self, force_train: bool = False) -> None:
        """Load synthetic data, optionally train/load models, generate alerts."""
        with self.lock:
            if self.bootstrapped and not force_train:
                return
            logger.info("Bootstrapping platform store (data_mode=%s)", self.data_mode)
            try:
                self.es.ensure_indices()
            except Exception as exc:  # noqa: BLE001
                logger.warning("ES ensure_indices skipped: %s", exc)

            # Prefer existing synthetic files; else generate
            events_path = ROOT / "data" / "synthetic" / "events.jsonl"
            if not events_path.exists():
                from ml.data.ingestion.synthetic import SyntheticDataGenerator

                gen = SyntheticDataGenerator(num_employees=40, days=21, seed=42)
                gen.save(ROOT / "data" / "synthetic")

            self._load_synthetic_events()
            self._load_or_train_models(force_train=force_train)
            self.bootstrapped = True
            logger.info(
                "Bootstrap complete: %d events, %d employees, %d alerts, model_loaded=%s",
                len(self.events),
                len(self.employees),
                len(self.alerts),
                self.model_loaded,
            )

    def _load_synthetic_events(self) -> None:
        events_path = ROOT / "data" / "synthetic" / "events.jsonl"
        profiles_path = ROOT / "data" / "synthetic" / "profiles.json"
        events: list[dict[str, Any]] = []
        with events_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    events.append(json.loads(line))
        self.events = events
        self.data_mode = "synthetic"
        if events:
            self.last_event_at = events[-1].get("timestamp")

        profiles = []
        if profiles_path.exists():
            with profiles_path.open("r", encoding="utf-8") as fh:
                profiles = json.load(fh)

        emp_map: dict[str, dict[str, Any]] = {}
        for p in profiles:
            emp_map[p["employee_id"]] = {
                "employee_id": p["employee_id"],
                "department": p.get("department"),
                "total_events": 0,
                "risk_score": 0.0,
                "last_activity": None,
                "behavioral_status": "WATCH" if p.get("is_anomalous") else "NORMAL",
                "active_alerts": 0,
                "is_anomalous_profile": bool(p.get("is_anomalous")),
                "scenario": p.get("scenario"),
                "work_start_hour": p.get("work_start_hour"),
                "work_end_hour": p.get("work_end_hour"),
            }

        for e in events:
            emp = e["employee_id"]
            if emp not in emp_map:
                emp_map[emp] = {
                    "employee_id": emp,
                    "department": e.get("department"),
                    "total_events": 0,
                    "risk_score": 0.0,
                    "last_activity": None,
                    "behavioral_status": "NORMAL",
                    "active_alerts": 0,
                }
            emp_map[emp]["total_events"] += 1
            emp_map[emp]["last_activity"] = e.get("timestamp")
            if e.get("department"):
                emp_map[emp]["department"] = e.get("department")
            self.es.index_doc("employee-events", e["event_id"], e)

        self.employees = emp_map

    def _load_or_train_models(self, force_train: bool = False) -> None:
        from ml.data.ingestion.schema import UnifiedEvent
        from ml.inference.service import InferenceService
        from ml.training.trainer import ModelTrainer

        ckpt_root = ROOT / self.settings.ml_checkpoint_dir
        latest = ckpt_root / "latest.json"
        need_train = force_train or not latest.exists()

        if need_train:
            logger.info("Training models for demo bootstrap (CPU, short epochs)...")
            events = [UnifiedEvent.model_validate(e) for e in self.events]
            # Subsample for faster first boot if huge
            if len(events) > 25000:
                events = events[::2]
            trainer = ModelTrainer(
                checkpoint_dir=ckpt_root,
                epochs=5,
                batch_size=64,
                device=self.settings.ml_device,
            )
            artifacts = trainer.train(events, run_name="bootstrap_demo")
            self.last_trained_at = artifacts.metadata.get("created_at")
            self.metrics = artifacts.metadata.get("metrics") or {}
            ckpt = artifacts.checkpoint_dir
        else:
            with latest.open("r", encoding="utf-8") as fh:
                info = json.load(fh)
            ckpt = Path(info["path"])
            metrics_path = ckpt / "metrics.json"
            if metrics_path.exists():
                with metrics_path.open("r", encoding="utf-8") as fh:
                    self.metrics = json.load(fh)
            meta_path = ckpt / "metadata.json"
            if meta_path.exists():
                with meta_path.open("r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                self.last_trained_at = meta.get("created_at")

        service = InferenceService()
        service.load(ckpt)
        self.model_loaded = True

        # Score and create alerts
        events = [UnifiedEvent.model_validate(e) for e in self.events]
        # Use a stride sample for scoring speed on large sets
        if len(events) > 20000:
            events = events[::2]
        result = service.score_events(events, generate_alerts=True)
        self.scores = result["scores"]
        self.features_summary = (
            result["features"].tail(200).to_dict(orient="records")
            if hasattr(result["features"], "tail")
            else []
        )

        # Keep top alerts / unique employee high scores to avoid flooding
        alerts = sorted(result["alerts"], key=lambda a: a["anomaly_score"], reverse=True)
        # Cap for demo UI
        alerts = alerts[:80]
        self.alerts = {a["alert_id"]: a for a in alerts}

        # Update employee risk scores
        emp_max: dict[str, float] = {}
        for s in self.scores:
            emp = s["employee_id"]
            emp_max[emp] = max(emp_max.get(emp, 0.0), float(s["hybrid_score"]))
        for emp, score in emp_max.items():
            if emp in self.employees:
                self.employees[emp]["risk_score"] = round(score, 4)
                if score >= self.settings.ml_risk_high:
                    self.employees[emp]["behavioral_status"] = "HIGH_RISK"
                elif score >= self.settings.ml_risk_medium:
                    self.employees[emp]["behavioral_status"] = "ELEVATED"

        for alert in alerts:
            emp = alert["employee_id"]
            if emp in self.employees and alert["status"] in {"OPEN", "INVESTIGATING"}:
                self.employees[emp]["active_alerts"] += 1
            self.es.index_doc("anomaly-alerts", alert["alert_id"], alert)

        # Load baselines if present
        baselines_path = Path(ckpt) / "baselines.json"
        if baselines_path.exists():
            with baselines_path.open("r", encoding="utf-8") as fh:
                self.baselines = json.load(fh)

    # -------------------- queries --------------------

    def overview(self) -> dict[str, Any]:
        alerts = list(self.alerts.values())
        high = sum(1 for a in alerts if a["risk_level"] == "HIGH")
        critical = sum(1 for a in alerts if a["risk_level"] == "CRITICAL")
        investigating = sum(1 for a in alerts if a["status"] == "INVESTIGATING")
        recent = sorted(alerts, key=lambda a: a["timestamp"], reverse=True)[:10]
        return {
            "data_mode": self.data_mode,
            "monitored_employees": len(self.employees),
            "total_events": len(self.events),
            "total_anomalies": len(alerts),
            "high_risk_alerts": high,
            "critical_alerts": critical,
            "under_investigation": investigating,
            "model_stats": {
                "model_loaded": self.model_loaded,
                "last_trained_at": self.last_trained_at,
                "metrics": self.metrics,
            },
            "recent_activities": recent,
            "disclaimer": (
                "SYNTHETIC DEMONSTRATION MODE — results are not real-world detection performance."
                if self.data_mode == "synthetic"
                else None
            ),
        }

    def list_employees(
        self,
        q: Optional[str] = None,
        department: Optional[str] = None,
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        items = list(self.employees.values())
        if q:
            ql = q.lower()
            items = [e for e in items if ql in e["employee_id"].lower()]
        if department:
            items = [e for e in items if (e.get("department") or "") == department]
        items = sorted(items, key=lambda e: e.get("risk_score", 0), reverse=True)
        total = len(items)
        start = (page - 1) * page_size
        return {"items": items[start : start + page_size], "total": total, "page": page, "page_size": page_size}

    def get_employee(self, employee_id: str) -> Optional[dict[str, Any]]:
        return self.employees.get(employee_id)

    def employee_activity(self, employee_id: str, limit: int = 100) -> list[dict[str, Any]]:
        ev = [e for e in self.events if e["employee_id"] == employee_id]
        return ev[-limit:]

    def employee_baseline(self, employee_id: str) -> Optional[dict[str, Any]]:
        return self.baselines.get(employee_id)

    def employee_anomalies(self, employee_id: str) -> list[dict[str, Any]]:
        return [a for a in self.alerts.values() if a["employee_id"] == employee_id]

    def list_alerts(
        self,
        risk_level: Optional[str] = None,
        status: Optional[str] = None,
        employee_id: Optional[str] = None,
        q: Optional[str] = None,
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        items = list(self.alerts.values())
        if risk_level:
            items = [a for a in items if a["risk_level"] == risk_level]
        if status:
            items = [a for a in items if a["status"] == status]
        if employee_id:
            items = [a for a in items if a["employee_id"] == employee_id]
        if q:
            ql = q.lower()
            items = [
                a
                for a in items
                if ql in a["alert_id"].lower() or ql in a["employee_id"].lower() or ql in a.get("anomaly_category", "").lower()
            ]
        items = sorted(items, key=lambda a: a["timestamp"], reverse=True)
        total = len(items)
        start = (page - 1) * page_size
        return {"items": items[start : start + page_size], "total": total, "page": page, "page_size": page_size}

    def get_alert(self, alert_id: str) -> Optional[dict[str, Any]]:
        return self.alerts.get(alert_id)

    def update_alert_status(self, alert_id: str, status: str, actor: str, note: Optional[str] = None) -> Optional[dict[str, Any]]:
        alert = self.alerts.get(alert_id)
        if not alert:
            return None
        alert["status"] = status
        hist = {
            "status": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "actor": actor,
            "note": note or "",
        }
        alert.setdefault("status_history", []).append(hist)
        if note:
            alert.setdefault("notes", []).append(
                {"timestamp": hist["timestamp"], "actor": actor, "note": note}
            )
        self.es.index_doc("anomaly-alerts", alert_id, alert)
        return alert

    def add_alert_note(self, alert_id: str, actor: str, note: str) -> Optional[dict[str, Any]]:
        alert = self.alerts.get(alert_id)
        if not alert:
            return None
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "actor": actor,
            "note": note,
        }
        alert.setdefault("notes", []).append(entry)
        return alert

    def create_investigation(self, alert_id: str, actor: str, note: Optional[str] = None) -> Optional[dict[str, Any]]:
        alert = self.alerts.get(alert_id)
        if not alert:
            return None
        inv_id = f"INV-{uuid4().hex[:10].upper()}"
        now = datetime.now(timezone.utc).isoformat()
        notes = []
        if note:
            notes.append({"timestamp": now, "actor": actor, "note": note})
        inv = {
            "investigation_id": inv_id,
            "alert_id": alert_id,
            "employee_id": alert["employee_id"],
            "status": "OPEN",
            "notes": notes,
            "created_at": now,
            "updated_at": now,
        }
        self.investigations[inv_id] = inv
        self.update_alert_status(alert_id, "INVESTIGATING", actor, note or "Investigation opened")
        self.es.index_doc("security-investigations", inv_id, inv)
        return inv

    def list_events(self, employee_id: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        items = self.events
        if employee_id:
            items = [e for e in items if e["employee_id"] == employee_id]
        return items[-limit:]

    def anomaly_trends(self) -> list[dict[str, Any]]:
        from collections import Counter

        c: Counter[str] = Counter()
        for a in self.alerts.values():
            day = str(a["timestamp"])[:10]
            c[day] += 1
        return [{"date": d, "count": c[d]} for d in sorted(c.keys())]

    def risk_distribution(self) -> list[dict[str, Any]]:
        from collections import Counter

        c = Counter(a["risk_level"] for a in self.alerts.values())
        return [{"risk_level": k, "count": v} for k, v in c.items()]

    def category_distribution(self) -> list[dict[str, Any]]:
        from collections import Counter

        c = Counter(a.get("anomaly_category", "UNKNOWN") for a in self.alerts.values())
        return [{"category": k, "count": v} for k, v in c.items()]

    def department_anomalies(self) -> list[dict[str, Any]]:
        from collections import Counter

        c = Counter((a.get("department") or "UNKNOWN") for a in self.alerts.values())
        return [{"department": k, "count": v} for k, v in c.items()]

    def system_health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "data_mode": self.data_mode,
            "services": {
                "api": {"status": "ok"},
                "elasticsearch": self.es.health(),
                "ml_inference": {
                    "status": "ok" if self.model_loaded else "not_loaded",
                    "last_trained_at": self.last_trained_at,
                },
                "flink": {
                    "status": "simulation" if self.settings.flink_simulation_mode else "configured",
                    "simulation_mode": self.settings.flink_simulation_mode,
                },
                "postgres": {"status": "sqlite_or_configured"},
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "last_processed_event": self.last_event_at,
        }

    def investigation_timeline(self, alert_id: str) -> list[dict[str, Any]]:
        alert = self.alerts.get(alert_id)
        if not alert:
            return []
        emp = alert["employee_id"]
        # Related events around alert time
        related = [e for e in self.events if e["employee_id"] == emp]
        # take last 40 for timeline
        timeline = sorted(related, key=lambda e: e["timestamp"])[-40:]
        return timeline


_store: Optional[PlatformStore] = None


def get_store() -> PlatformStore:
    global _store
    if _store is None:
        _store = PlatformStore()
    return _store
