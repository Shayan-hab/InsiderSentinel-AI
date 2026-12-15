"""Integration test for streaming simulation aggregations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.data.ingestion.synthetic import SyntheticDataGenerator
from streaming.simulation.batch_simulator import run_simulation


def test_batch_simulation(tmp_path):
    gen = SyntheticDataGenerator(num_employees=5, days=2, seed=3)
    out_dir = tmp_path / "syn"
    paths = gen.save(out_dir)
    agg_path = tmp_path / "aggs.jsonl"
    summary = run_simulation(paths["events"], agg_path, window_minutes=60)
    assert summary["processing_mode"] == "SIMULATION"
    assert summary["output_windows"] > 0
    line = agg_path.read_text(encoding="utf-8").splitlines()[0]
    doc = json.loads(line)
    assert "employee_id" in doc
    assert doc["processing_mode"] == "SIMULATION"
