"""Batch simulation of the Flink behavioral window pipeline.

Uses the SAME aggregation operators as the PyFlink job.
Clearly labeled as simulation mode — not a substitute claim for a live Flink cluster.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from streaming.flink.operators.aggregations import aggregate_events

logger = logging.getLogger(__name__)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    events = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                events.append(json.loads(line))
    return events


def run_simulation(
    input_path: str | Path,
    output_path: str | Path,
    window_minutes: int = 15,
) -> dict[str, Any]:
    input_path = Path(input_path)
    output_path = Path(output_path)
    events = load_jsonl(input_path)
    aggs = aggregate_events(events, window_minutes=window_minutes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for agg in aggs:
            doc = agg.to_dict()
            doc["processing_mode"] = "SIMULATION"
            fh.write(json.dumps(doc) + "\n")
    summary = {
        "processing_mode": "SIMULATION",
        "note": (
            "This run used the batch simulator with the same aggregation operators "
            "as the PyFlink job. It is NOT a live Flink cluster execution."
        ),
        "input_events": len(events),
        "output_windows": len(aggs),
        "window_minutes": window_minutes,
        "output_path": str(output_path),
    }
    logger.info("Simulation complete: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate Flink window aggregation")
    parser.add_argument("--input", type=str, default="data/synthetic/events.jsonl")
    parser.add_argument("--output", type=str, default="data/processed/window_aggs.jsonl")
    parser.add_argument("--window-minutes", type=int, default=15)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run_simulation(args.input, args.output, args.window_minutes)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
