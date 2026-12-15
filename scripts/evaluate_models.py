#!/usr/bin/env python3
"""Evaluate saved model checkpoints and write a report."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.ingestion.synthetic import SyntheticDataGenerator
from ml.evaluation.metrics import evaluate_models
from ml.inference.service import InferenceService
from ml.training.trainer import ModelTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate UEBA models")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--checkpoint-root", type=str, default="ml/checkpoints")
    parser.add_argument("--output", type=str, default="data/processed/evaluation_report.json")
    parser.add_argument("--employees", type=int, default=40)
    parser.add_argument("--days", type=int, default=21)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    service = InferenceService(checkpoint_dir=args.checkpoint_root)
    ckpt = args.checkpoint_dir or service.resolve_latest(args.checkpoint_root)
    service.load(ckpt)

    # Rebuild a holdout-style synthetic set with a different seed for demo evaluation
    gen = SyntheticDataGenerator(num_employees=args.employees, days=args.days, seed=99)
    events = gen.generate()
    trainer = ModelTrainer()
    prepared = trainer.prepare_from_events(events)
    test_seq = prepared["test_seq"]
    test_loader = prepared["seq_builder"].dataloader(test_seq, batch_size=64, shuffle=False)

    assert service.hybrid is not None
    hybrid = service.hybrid.score(test_loader)
    y = test_seq.labels

    results = {
        "transformer": (y, hybrid.transformer_scores, service.transformer.threshold or 0.75),
        "lstm": (y, hybrid.lstm_scores, service.lstm.threshold or 0.75),
        "hybrid": (y, hybrid.hybrid_scores, service.hybrid.threshold),
    }
    if service.isolation is not None and len(prepared["test_feat"]):
        flat = prepared["test_feat"][prepared["seq_builder"].feature_columns].fillna(0.0).values
        iso_scores = service.isolation.anomaly_scores(flat)
        iso_y = prepared["test_feat"]["is_malicious"].astype(int).values
        results["isolation_forest"] = (iso_y, iso_scores, service.isolation.threshold or 0.75)

    report = evaluate_models(results, output_path=args.output, data_mode="synthetic")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
