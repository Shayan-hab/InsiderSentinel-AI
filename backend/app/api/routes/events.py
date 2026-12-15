"""Event ingest and query routes."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from backend.app.api.dependencies.auth import get_current_user
from backend.app.models.entities import User
from backend.app.services.platform_store import get_store
from ml.data.ingestion.normalizer import EventNormalizer

router = APIRouter(prefix="/api/events", tags=["events"])


class IngestRequest(BaseModel):
    events: list[dict[str, Any]]


@router.get("")
def list_events(
    employee_id: Optional[str] = None,
    limit: int = Query(100, ge=1, le=1000),
    user: User = Depends(get_current_user),
) -> list[dict]:
    return get_store().list_events(employee_id=employee_id, limit=limit)


@router.get("/{event_id}")
def get_event(event_id: str, user: User = Depends(get_current_user)) -> dict:
    for e in get_store().events:
        if e.get("event_id") == event_id:
            return e
    raise HTTPException(status_code=404, detail="Event not found")


@router.post("/ingest")
def ingest_events(body: IngestRequest, user: User = Depends(get_current_user)) -> dict:
    normalizer = EventNormalizer()
    accepted = normalizer.normalize_batch(body.events)
    store = get_store()
    for event in accepted:
        doc = event.to_index_doc()
        store.events.append(doc)
        store.last_event_at = doc["timestamp"]
        emp = doc["employee_id"]
        if emp not in store.employees:
            store.employees[emp] = {
                "employee_id": emp,
                "department": doc.get("department"),
                "total_events": 0,
                "risk_score": 0.0,
                "last_activity": doc.get("timestamp"),
                "behavioral_status": "NORMAL",
                "active_alerts": 0,
            }
        store.employees[emp]["total_events"] += 1
        store.employees[emp]["last_activity"] = doc.get("timestamp")
        store.es.index_doc("employee-events", doc["event_id"], doc)
    return {
        "received": normalizer.stats["received"],
        "accepted": normalizer.stats["valid"],
        "invalid": normalizer.stats["invalid"],
        "duplicates": normalizer.stats["duplicates"],
    }
