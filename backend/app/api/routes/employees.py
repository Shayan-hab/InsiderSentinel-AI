"""Employee monitoring routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.api.dependencies.auth import get_current_user
from backend.app.models.entities import User
from backend.app.schemas.api import PaginatedEmployees
from backend.app.services.platform_store import get_store

router = APIRouter(prefix="/api/employees", tags=["employees"])


@router.get("", response_model=PaginatedEmployees)
def list_employees(
    q: Optional[str] = None,
    department: Optional[str] = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=200),
    user: User = Depends(get_current_user),
) -> PaginatedEmployees:
    return PaginatedEmployees(**get_store().list_employees(q=q, department=department, page=page, page_size=page_size))


@router.get("/{employee_id}")
def get_employee(employee_id: str, user: User = Depends(get_current_user)) -> dict:
    emp = get_store().get_employee(employee_id)
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")
    return emp


@router.get("/{employee_id}/activity")
def employee_activity(
    employee_id: str,
    limit: int = Query(100, ge=1, le=1000),
    user: User = Depends(get_current_user),
) -> list[dict]:
    if not get_store().get_employee(employee_id):
        raise HTTPException(status_code=404, detail="Employee not found")
    return get_store().employee_activity(employee_id, limit=limit)


@router.get("/{employee_id}/baseline")
def employee_baseline(employee_id: str, user: User = Depends(get_current_user)) -> dict:
    bl = get_store().employee_baseline(employee_id)
    if not bl:
        return {
            "employee_id": employee_id,
            "cold_start": True,
            "notes": ["No baseline available yet for this employee."],
        }
    return bl


@router.get("/{employee_id}/anomalies")
def employee_anomalies(employee_id: str, user: User = Depends(get_current_user)) -> list[dict]:
    return get_store().employee_anomalies(employee_id)
