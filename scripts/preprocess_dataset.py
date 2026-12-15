#!/usr/bin/env python3
"""Preprocess CERT or synthetic events into feature tables."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.features.behavioral import BehavioralFeatureEngineer
from ml.data.ingestion.cert_adapter import CERTDatasetAdapter
from ml.data.ingestion.synthetic import SyntheticDataGenerator
from ml.data.preprocessing.pipeline import PreprocessingPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess events into behavioral features")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cert-path", type=str, default="data/raw/cert")
    parser.add_argument("--limit", type=int, default=50000)
    parser.add_argument("--window", type=str, default="1h")
    parser.add_argument("--output", type=str, default="data/processed/features.parquet")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.synthetic or not Path(args.cert_path).exists():
        events = SyntheticDataGenerator(num_employees=40, days=21, seed=42).generate()
        mode = "synthetic"
    else:
        events = CERTDatasetAdapter(args.cert_path).load_all(limit_per_source=args.limit)
        mode = "cert"

    pre = PreprocessingPipeline()
    df = pre.fit_transform(events)
    feat = BehavioralFeatureEngineer(window=args.window).build_window_features(df)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        try:
            feat.to_parquet(out, index=False)
        except Exception:
            out = out.with_suffix(".csv")
            feat.to_csv(out, index=False)
    else:
        feat.to_csv(out, index=False)

    summary = {
        "data_mode": mode,
        "events": len(events),
        "feature_windows": len(feat),
        "output": str(out),
    }
    with (out.parent / "preprocess_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
