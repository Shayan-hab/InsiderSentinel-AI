"""Preprocessing pipeline: cleaning, encoding, scaling, leakage-safe splits."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ml.data.ingestion.schema import UnifiedEvent

logger = logging.getLogger(__name__)


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    split_dates: dict[str, str]


class PreprocessingPipeline:
    """Transform UnifiedEvent lists into model-ready tabular frames."""

    CATEGORICAL_COLS = ["event_type", "department", "source", "action"]
    NUMERIC_META_KEYS = ["attachment_count", "files_transferred", "bytes"]

    def __init__(self) -> None:
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.fitted = False
        self.feature_columns: list[str] = []

    def events_to_dataframe(self, events: list[UnifiedEvent]) -> pd.DataFrame:
        if not events:
            return pd.DataFrame()
        rows = []
        for e in events:
            row = {
                "event_id": e.event_id,
                "timestamp": e.timestamp,
                "employee_id": e.employee_id,
                "department": e.department or "UNKNOWN",
                "event_type": e.event_type.value,
                "resource": e.resource or "",
                "action": e.action or e.event_type.value,
                "device_id": e.device_id or "",
                "ip_address": e.ip_address or "",
                "source": e.source.value,
                "data_mode": e.data_mode,
                "is_malicious": bool(e.is_malicious) if e.is_malicious is not None else False,
                "scenario_id": e.scenario_id,
                "hour": e.timestamp.hour,
                "day_of_week": e.timestamp.weekday(),
                "is_weekend": int(e.timestamp.weekday() >= 5),
            }
            for key in self.NUMERIC_META_KEYS:
                val = e.metadata.get(key, 0) if e.metadata else 0
                try:
                    row[key] = float(val) if val is not None else 0.0
                except (TypeError, ValueError):
                    row[key] = 0.0
            rows.append(row)
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values(["employee_id", "timestamp"]).reset_index(drop=True)
        return df

    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in ["department", "resource", "action", "device_id", "ip_address"]:
            if col in out.columns:
                out[col] = out[col].fillna("UNKNOWN").replace("", "UNKNOWN")
        for col in self.NUMERIC_META_KEYS:
            if col in out.columns:
                out[col] = out[col].fillna(0.0)
        return out

    def fit_encoders(self, df: pd.DataFrame) -> None:
        for col in self.CATEGORICAL_COLS:
            if col not in df.columns:
                continue
            enc = LabelEncoder()
            values = df[col].astype(str).fillna("UNKNOWN")
            # Reserve UNKNOWN
            uniq = sorted(set(values.tolist()) | {"UNKNOWN"})
            enc.fit(uniq)
            self.label_encoders[col] = enc
        self.fitted = True

    def transform_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Encoders not fitted. Call fit_encoders() first.")
        out = df.copy()
        for col, enc in self.label_encoders.items():
            if col not in out.columns:
                continue
            values = out[col].astype(str).fillna("UNKNOWN")
            known = set(enc.classes_)
            values = values.apply(lambda v: v if v in known else "UNKNOWN")
            out[f"{col}_encoded"] = enc.transform(values)
        return out

    def fit_scaler(self, df: pd.DataFrame, columns: list[str]) -> None:
        present = [c for c in columns if c in df.columns]
        self.feature_columns = present
        if present:
            self.scaler.fit(df[present].astype(float).values)

    def transform_scaler(self, df: pd.DataFrame) -> np.ndarray:
        if not self.feature_columns:
            return np.zeros((len(df), 0), dtype=np.float32)
        return self.scaler.transform(df[self.feature_columns].astype(float).values).astype(np.float32)

    def temporal_split(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> TemporalSplit:
        """Split by time to prevent future leakage into training."""
        if df.empty:
            empty = pd.DataFrame()
            return TemporalSplit(empty, empty, empty, {})
        df = df.sort_values("timestamp")
        times = df["timestamp"].values
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        train = df.iloc[:train_end].copy()
        validation = df.iloc[train_end:val_end].copy()
        test = df.iloc[val_end:].copy()
        split_dates = {
            "train_end": str(pd.Timestamp(times[train_end - 1])) if train_end else "",
            "val_end": str(pd.Timestamp(times[val_end - 1])) if val_end > train_end else "",
            "test_end": str(pd.Timestamp(times[-1])) if n else "",
        }
        logger.info(
            "Temporal split — train=%d val=%d test=%d | %s",
            len(train),
            len(validation),
            len(test),
            split_dates,
        )
        return TemporalSplit(train, validation, test, split_dates)

    def fit_transform(self, events: list[UnifiedEvent]) -> pd.DataFrame:
        df = self.events_to_dataframe(events)
        df = self.handle_missing(df)
        self.fit_encoders(df)
        df = self.transform_categoricals(df)
        return df

    def transform(self, events: list[UnifiedEvent]) -> pd.DataFrame:
        df = self.events_to_dataframe(events)
        df = self.handle_missing(df)
        df = self.transform_categoricals(df)
        return df
