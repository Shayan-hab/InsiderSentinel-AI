"""System health and service status routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.dependencies.auth import get_current_user
from backend.app.models.entities import User
from backend.app.schemas.api import HealthResponse
from backend.app.services.platform_store import get_store

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    # Public health endpoint (no auth) for Docker healthchecks
    return HealthResponse(**get_store().system_health())


@router.get("/services")
def services(user: User = Depends(get_current_user)) -> dict:
    return get_store().system_health()
