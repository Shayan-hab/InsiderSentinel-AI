"""WebSocket endpoint for live alert notifications."""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.app.services.platform_store import get_store

logger = logging.getLogger(__name__)
router = APIRouter(tags=["websocket"])


class ConnectionManager:
    def __init__(self) -> None:
        self.active: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active:
            self.active.remove(websocket)

    async def broadcast(self, message: dict) -> None:
        dead = []
        for ws in self.active:
            try:
                await ws.send_text(json.dumps(message, default=str))
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


@router.websocket("/ws/alerts")
async def alerts_ws(websocket: WebSocket) -> None:
    await manager.connect(websocket)
    store = get_store()
    try:
        # Send a snapshot of recent open alerts on connect
        recent = sorted(store.alerts.values(), key=lambda a: a["timestamp"], reverse=True)[:5]
        await websocket.send_text(
            json.dumps({"type": "snapshot", "alerts": recent, "data_mode": store.data_mode}, default=str)
        )
        while True:
            # Keep-alive / client pings
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                if data == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "heartbeat"}))
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as exc:  # noqa: BLE001
        logger.debug("WebSocket closed: %s", exc)
        manager.disconnect(websocket)
