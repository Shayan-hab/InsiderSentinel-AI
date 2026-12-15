"""Investigation workflow routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.app.api.dependencies.auth import get_current_user
from backend.app.models.entities import User
from backend.app.schemas.api import InvestigationCreate
from backend.app.services.platform_store import get_store

router = APIRouter(prefix="/api/investigations", tags=["investigations"])


class NoteBody(BaseModel):
    note: str


@router.get("")
def list_investigations(user: User = Depends(get_current_user)) -> list[dict]:
    return list(get_store().investigations.values())


@router.get("/{investigation_id}")
def get_investigation(investigation_id: str, user: User = Depends(get_current_user)) -> dict:
    inv = get_store().investigations.get(investigation_id)
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found")
    return inv


@router.post("")
def create_investigation(body: InvestigationCreate, user: User = Depends(get_current_user)) -> dict:
    inv = get_store().create_investigation(body.alert_id, actor=user.username, note=body.note)
    if not inv:
        raise HTTPException(status_code=404, detail="Alert not found")
    return inv


@router.post("/{investigation_id}/notes")
def add_note(investigation_id: str, body: NoteBody, user: User = Depends(get_current_user)) -> dict:
    inv = get_store().investigations.get(investigation_id)
    if not inv:
        raise HTTPException(status_code=404, detail="Investigation not found")
    from datetime import datetime, timezone

    inv.setdefault("notes", []).append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "actor": user.username,
            "note": body.note,
        }
    )
    inv["updated_at"] = datetime.now(timezone.utc).isoformat()
    return inv
