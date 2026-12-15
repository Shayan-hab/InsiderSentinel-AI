"""Alert management routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.api.dependencies.auth import get_current_user
from backend.app.models.entities import User
from backend.app.schemas.api import AlertNoteCreate, AlertStatusUpdate, PaginatedAlerts
from backend.app.services.platform_store import get_store

router = APIRouter(prefix="/api/alerts", tags=["alerts"])


@router.get("", response_model=PaginatedAlerts)
def list_alerts(
    risk_level: Optional[str] = None,
    status: Optional[str] = None,
    employee_id: Optional[str] = None,
    q: Optional[str] = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=200),
    user: User = Depends(get_current_user),
) -> PaginatedAlerts:
    data = get_store().list_alerts(
        risk_level=risk_level,
        status=status,
        employee_id=employee_id,
        q=q,
        page=page,
        page_size=page_size,
    )
    return PaginatedAlerts(**data)


@router.get("/{alert_id}")
def get_alert(alert_id: str, user: User = Depends(get_current_user)) -> dict:
    alert = get_store().get_alert(alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    timeline = get_store().investigation_timeline(alert_id)
    baseline = get_store().employee_baseline(alert["employee_id"])
    employee = get_store().get_employee(alert["employee_id"])
    return {
        **alert,
        "timeline": timeline,
        "baseline": baseline,
        "employee": employee,
    }


@router.patch("/{alert_id}/status")
def update_status(
    alert_id: str,
    body: AlertStatusUpdate,
    user: User = Depends(get_current_user),
) -> dict:
    allowed = {"OPEN", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"}
    if body.status not in allowed:
        raise HTTPException(status_code=400, detail=f"status must be one of {sorted(allowed)}")
    alert = get_store().update_alert_status(alert_id, body.status, actor=user.username, note=body.note)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    return alert


@router.post("/{alert_id}/notes")
def add_note(
    alert_id: str,
    body: AlertNoteCreate,
    user: User = Depends(get_current_user),
) -> dict:
    alert = get_store().add_alert_note(alert_id, actor=user.username, note=body.note)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    return alert
