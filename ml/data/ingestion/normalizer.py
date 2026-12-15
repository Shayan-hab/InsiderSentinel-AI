"""Event normalization, validation, deduplication, and batch ingest helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from ml.data.ingestion.schema import (
    EventSource,
    EventType,
    UnifiedEvent,
    event_fingerprint,
    validate_event,
)

logger = logging.getLogger(__name__)


class EventNormalizer:
    """Validate, normalize, and deduplicate employee activity events."""

    def __init__(self, drop_duplicates: bool = True) -> None:
        self.drop_duplicates = drop_duplicates
        self._seen: set[str] = set()
        self.stats: dict[str, int] = {
            "received": 0,
            "valid": 0,
            "invalid": 0,
            "duplicates": 0,
        }

    def reset_stats(self) -> None:
        self.stats = {k: 0 for k in self.stats}
        self._seen.clear()

    def normalize_one(self, payload: dict[str, Any]) -> Optional[UnifiedEvent]:
        self.stats["received"] += 1
        try:
            event = validate_event(payload)
        except Exception as exc:  # noqa: BLE001 — collect invalid records
            self.stats["invalid"] += 1
            logger.debug("Invalid event rejected: %s | payload=%s", exc, payload)
            return None

        if self.drop_duplicates:
            fp = event_fingerprint(event)
            if fp in self._seen:
                self.stats["duplicates"] += 1
                return None
            self._seen.add(fp)

        self.stats["valid"] += 1
        return event

    def normalize_batch(self, payloads: Iterable[dict[str, Any]]) -> list[UnifiedEvent]:
        events: list[UnifiedEvent] = []
        for payload in payloads:
            event = self.normalize_one(payload)
            if event is not None:
                events.append(event)
        return events

    def from_dataframe(
        self,
        df: pd.DataFrame,
        column_map: Optional[dict[str, str]] = None,
        defaults: Optional[dict[str, Any]] = None,
    ) -> list[UnifiedEvent]:
        """Map a DataFrame into UnifiedEvent records using an optional column map."""
        defaults = defaults or {}
        records: list[dict[str, Any]] = []
        for row in df.to_dict(orient="records"):
            payload: dict[str, Any] = dict(defaults)
            if column_map:
                for src_col, dest_field in column_map.items():
                    if src_col in row and row[src_col] is not None and not (
                        isinstance(row[src_col], float) and pd.isna(row[src_col])
                    ):
                        payload[dest_field] = row[src_col]
            else:
                payload.update({k: v for k, v in row.items() if pd.notna(v)})
            # Preserve unmatched columns in metadata
            mapped_src = set(column_map.keys()) if column_map else set()
            meta = payload.get("metadata") or {}
            if not isinstance(meta, dict):
                meta = {}
            for key, value in row.items():
                if key not in mapped_src and pd.notna(value):
                    meta.setdefault(str(key), value)
            payload["metadata"] = meta
            records.append(payload)
        return self.normalize_batch(records)

    def from_json_file(self, path: str | Path) -> list[UnifiedEvent]:
        path = Path(path)
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            data = data.get("events", [data])
        if not isinstance(data, list):
            raise ValueError(f"JSON file must contain a list or {{events: [...]}}: {path}")
        return self.normalize_batch(data)

    def from_csv_file(
        self,
        path: str | Path,
        column_map: Optional[dict[str, str]] = None,
        defaults: Optional[dict[str, Any]] = None,
        **read_csv_kwargs: Any,
    ) -> list[UnifiedEvent]:
        df = pd.read_csv(path, **read_csv_kwargs)
        return self.from_dataframe(df, column_map=column_map, defaults=defaults)

    def to_dataframe(self, events: list[UnifiedEvent]) -> pd.DataFrame:
        if not events:
            return pd.DataFrame()
        return pd.DataFrame([e.model_dump() for e in events])

    @staticmethod
    def coerce_event_type(raw: str) -> EventType:
        key = str(raw).strip().upper().replace(" ", "_").replace("-", "_")
        aliases = {
            "LOGON": EventType.LOGIN,
            "LOG_ON": EventType.LOGIN,
            "LOGOFF": EventType.LOGOUT,
            "LOG_OFF": EventType.LOGOUT,
            "CONNECT": EventType.USB_CONNECT,
            "DISCONNECT": EventType.USB_DISCONNECT,
            "SEND": EventType.EMAIL_SEND,
            "VIEW": EventType.FILE_ACCESS,
            "OPEN": EventType.FILE_ACCESS,
            "COPY": EventType.FILE_COPY,
            "DELETE": EventType.FILE_DELETE,
            "WRITE": EventType.FILE_UPLOAD,
            "READ": EventType.FILE_ACCESS,
        }
        if key in aliases:
            return aliases[key]
        try:
            return EventType(key)
        except ValueError:
            return EventType.OTHER

    @staticmethod
    def coerce_source(raw: str) -> EventSource:
        key = str(raw).strip().upper().replace(" ", "_").replace("-", "_")
        try:
            return EventSource(key)
        except ValueError:
            return EventSource.SYNTHETIC
