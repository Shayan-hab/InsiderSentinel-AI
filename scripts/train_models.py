#!/usr/bin/env python3
"""Train Transformer, LSTM, Isolation Forest, and hybrid detector."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.ingestion.cert_adapter import CERTDatasetAdapter
from ml.data.ingestion.synthetic import SyntheticDataGenerator
from ml.training.trainer import ModelTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train UEBA anomaly detection models")
    parser.add_argument("--synthetic", action="store_true", help="Train on synthetic demo data")
    parser.add_argument("--cert-path", type=str, default="data/raw/cert")
    parser.add_argument("--cert-limit", type=int, default=50000, help="Max rows per CERT source")
    parser.add_argument("--employees", type=int, default=40)
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--checkpoint-dir", type=str, default="ml/checkpoints")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    trainer = ModelTrainer(
        checkpoint_dir=args.checkpoint_dir,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        device=args.device,
    )

    if args.synthetic or not Path(args.cert_path).exists():
        if not args.synthetic:
            logging.warning("CERT path missing — falling back to synthetic training")
        artifacts = trainer.train_synthetic_demo(
            num_employees=args.employees,
            days=args.days,
            epochs=args.epochs,
        )
    else:
        adapter = CERTDatasetAdapter(args.cert_path)
        events = adapter.load_all(limit_per_source=args.cert_limit, include_http=False)
        if not events:
            logging.error("No CERT events loaded; use --synthetic")
            sys.exit(1)
        artifacts = trainer.train(events, run_name="cert_train")

    print("Training complete.")
    print(f"  Checkpoints: {artifacts.checkpoint_dir}")
    print(f"  Metrics:     {artifacts.metrics_path}")
    if artifacts.metadata.get("metrics", {}).get("warning"):
        print(f"  WARNING: {artifacts.metadata['metrics']['warning']}")


if __name__ == "__main__":
    main()
