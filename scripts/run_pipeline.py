#!/usr/bin/env python3
"""Run the end-to-end demo pipeline: generate -> train -> infer -> export alerts."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.ingestion.synthetic import SyntheticDataGenerator
from ml.inference.service import InferenceService
from ml.training.trainer import ModelTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full InsiderSentinel demo pipeline")
    parser.add_argument("--employees", type=int, default=40)
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--output", type=str, default="data/processed/pipeline_output.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logging.info("1/4 Generating synthetic data...")
    gen = SyntheticDataGenerator(num_employees=args.employees, days=args.days, seed=42)
    events = gen.generate()
    gen.save("data/synthetic")

    logging.info("2/4 Training models...")
    trainer = ModelTrainer(epochs=args.epochs, device="cpu")
    artifacts = trainer.train(events, run_name="pipeline_demo")

    logging.info("3/4 Running inference...")
    service = InferenceService()
    service.load(artifacts.checkpoint_dir)
    # Score a fresh anomalous-leaning window of the same distribution
    result = service.score_events(events, generate_alerts=True)

    logging.info("4/4 Writing pipeline output...")
    out = {
        "data_mode": "synthetic",
        "warning": "SYNTHETIC DATA — not real-world detection performance",
        "event_count": len(events),
        "alert_count": len(result["alerts"]),
        "threshold": result["threshold"],
        "checkpoint_dir": str(artifacts.checkpoint_dir),
        "metrics": artifacts.metadata.get("metrics"),
        "sample_alerts": result["alerts"][:10],
        "score_summary": {
            "n_scored": len(result["scores"]),
            "n_flagged": sum(1 for s in result["scores"] if s["predicted_anomaly"]),
            "max_hybrid_score": max((s["hybrid_score"] for s in result["scores"]), default=0.0),
        },
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(json.dumps({k: out[k] for k in out if k != "sample_alerts"}, indent=2))
    print(f"Full output: {path}")


if __name__ == "__main__":
    main()
