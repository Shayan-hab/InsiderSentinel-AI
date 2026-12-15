"""Dashboard analytics routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.dependencies.auth import get_current_user
from backend.app.models.entities import User
from backend.app.schemas.api import OverviewResponse
from backend.app.services.platform_store import get_store

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/overview", response_model=OverviewResponse)
def overview(user: User = Depends(get_current_user)) -> OverviewResponse:
    return OverviewResponse(**get_store().overview())


@router.get("/anomaly-trends")
def anomaly_trends(user: User = Depends(get_current_user)) -> list[dict]:
    return get_store().anomaly_trends()


@router.get("/risk-distribution")
def risk_distribution(user: User = Depends(get_current_user)) -> list[dict]:
    return get_store().risk_distribution()


@router.get("/category-distribution")
def category_distribution(user: User = Depends(get_current_user)) -> list[dict]:
    return get_store().category_distribution()


@router.get("/department-anomalies")
def department_anomalies(user: User = Depends(get_current_user)) -> list[dict]:
    return get_store().department_anomalies()
