"""Data schema, normalization, feature, and sequence tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.data.features.behavioral import BehavioralFeatureEngineer
from ml.data.ingestion.normalizer import EventNormalizer
from ml.data.ingestion.schema import EventType, UnifiedEvent, validate_event
from ml.data.ingestion.synthetic import SyntheticDataGenerator
from ml.data.preprocessing.pipeline import PreprocessingPipeline
from ml.data.sequences.builder import SequenceBuilder


def test_validate_event_ok():
    event = validate_event(
        {
            "timestamp": "2026-01-15T09:15:00Z",
            "employee_id": "EMP-001",
            "event_type": "FILE_ACCESS",
            "source": "FILE_SYSTEM",
            "resource": "report.pdf",
        }
    )
    assert event.employee_id == "EMP-001"
    assert event.event_type == EventType.FILE_ACCESS
    assert event.timestamp.tzinfo is not None


def test_invalid_timestamp_rejected():
    with pytest.raises(Exception):
        validate_event(
            {
                "timestamp": "not-a-date",
                "employee_id": "EMP-001",
                "event_type": "LOGIN",
                "source": "AUTHENTICATION",
            }
        )


def test_missing_employee_rejected():
    with pytest.raises(Exception):
        validate_event(
            {
                "timestamp": "2026-01-15T09:15:00Z",
                "employee_id": "  ",
                "event_type": "LOGIN",
                "source": "AUTHENTICATION",
            }
        )


def test_duplicate_detection():
    payload = {
        "timestamp": "2026-01-15T09:15:00Z",
        "employee_id": "EMP-001",
        "event_type": "LOGIN",
        "source": "AUTHENTICATION",
        "resource": "PC-1",
        "action": "LOGIN",
        "device_id": "PC-1",
    }
    norm = EventNormalizer()
    assert norm.normalize_one(payload) is not None
    assert norm.normalize_one(payload) is None
    assert norm.stats["duplicates"] == 1


def test_synthetic_and_features():
    gen = SyntheticDataGenerator(num_employees=8, days=5, seed=1)
    events = gen.generate()
    assert len(events) > 0
    assert any(e.is_malicious for e in events)

    pre = PreprocessingPipeline()
    df = pre.fit_transform(events)
    assert "employee_id" in df.columns

    eng = BehavioralFeatureEngineer(window="6h")
    feat = eng.build_window_features(df)
    assert len(feat) > 0
    assert "baseline_deviation" in feat.columns

    seq = SequenceBuilder(sequence_length=8)
    batch = seq.build(feat)
    assert batch.sequences.ndim == 3
    assert batch.sequences.shape[0] == len(batch.employee_ids)
