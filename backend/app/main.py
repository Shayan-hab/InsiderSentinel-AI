"""InsiderSentinel-AI FastAPI application entrypoint."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is importable for ml.* packages
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.api.routes import alerts, auth, dashboard, employees, events, investigations, ml, system, ws
from backend.app.core.config import get_settings
from backend.app.database.session import init_db, SessionLocal
from backend.app.models.entities import User
from backend.app.security.auth import hash_password
from backend.app.services.platform_store import get_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("insider_sentinel")

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description=(
        "AI-powered User and Entity Behavior Analytics (UEBA) platform for "
        "insider threat detection. Anomalies indicate suspicious behavior requiring "
        "investigation — not automatic proof of malicious intent."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(employees.router)
app.include_router(events.router)
app.include_router(alerts.router)
app.include_router(investigations.router)
app.include_router(ml.router)
app.include_router(system.router)
app.include_router(ws.router)


def seed_admin_user() -> None:
    db = SessionLocal()
    try:
        existing = db.query(User).filter(User.username == settings.admin_username).first()
        if existing:
            return
        user = User(
            username=settings.admin_username,
            email=settings.admin_email,
            hashed_password=hash_password(settings.admin_password),
            role="admin",
            is_active=True,
        )
        db.add(user)
        db.commit()
        logger.info("Seeded default analyst user '%s'", settings.admin_username)
    finally:
        db.close()


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    seed_admin_user()
    # Bootstrap may train models on first run — can take a few minutes on CPU
    store = get_store()
    try:
        store.bootstrap(force_train=False)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Bootstrap failed: %s", exc)


@app.get("/")
def root() -> dict:
    return {
        "name": settings.app_name,
        "status": "ok",
        "data_mode": get_store().data_mode,
        "docs": "/docs",
    }
