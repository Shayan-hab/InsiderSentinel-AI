"""Elasticsearch client with graceful degradation to in-memory store."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)

try:
    from elasticsearch import Elasticsearch

    ES_AVAILABLE = True
except ImportError:  # pragma: no cover
    ES_AVAILABLE = False
    Elasticsearch = None  # type: ignore


class ElasticsearchService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = None
        self.available = False
        self.prefix = self.settings.elasticsearch_index_prefix
        if ES_AVAILABLE:
            try:
                self.client = Elasticsearch(self.settings.elasticsearch_url, request_timeout=3)
                if self.client.ping():
                    self.available = True
                    logger.info("Connected to Elasticsearch at %s", self.settings.elasticsearch_url)
                else:
                    logger.warning("Elasticsearch ping failed — using memory fallback")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Elasticsearch unavailable (%s) — using memory fallback", exc)

    def index_name(self, name: str) -> str:
        return f"{self.prefix}-{name}"

    def ensure_indices(self) -> None:
        if not self.available or self.client is None:
            return
        mappings_path = Path(__file__).resolve().parents[3] / "infrastructure" / "elasticsearch" / "mappings.json"
        if not mappings_path.exists():
            return
        with mappings_path.open("r", encoding="utf-8") as fh:
            mappings = json.load(fh)
        for short_name, body in mappings.items():
            idx = self.index_name(short_name)
            if not self.client.indices.exists(index=idx):
                self.client.indices.create(index=idx, body=body)
                logger.info("Created index %s", idx)

    def index_doc(self, index_short: str, doc_id: str, body: dict[str, Any]) -> bool:
        if not self.available or self.client is None:
            return False
        try:
            self.client.index(index=self.index_name(index_short), id=doc_id, document=body)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("ES index failed: %s", exc)
            return False

    def search(
        self,
        index_short: str,
        query: dict[str, Any],
        size: int = 50,
    ) -> list[dict[str, Any]]:
        if not self.available or self.client is None:
            return []
        try:
            resp = self.client.search(index=self.index_name(index_short), query=query, size=size)
            return [h["_source"] for h in resp["hits"]["hits"]]
        except Exception as exc:  # noqa: BLE001
            logger.warning("ES search failed: %s", exc)
            return []

    def health(self) -> dict[str, Any]:
        if not self.available or self.client is None:
            return {"status": "unavailable", "mode": "memory_fallback"}
        try:
            return {"status": "ok", "cluster": self.client.cluster.health()}
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "detail": str(exc)}
