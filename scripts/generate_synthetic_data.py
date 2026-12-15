#!/usr/bin/env python3
"""Generate synthetic UEBA demonstration data."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.ingestion.synthetic import SyntheticDataGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic insider-threat demo data")
    parser.add_argument("--employees", type=int, default=50)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--anomaly-ratio", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="data/synthetic")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    gen = SyntheticDataGenerator(
        num_employees=args.employees,
        days=args.days,
        anomaly_ratio=args.anomaly_ratio,
        seed=args.seed,
    )
    paths = gen.save(args.output)
    print("Synthetic dataset written:")
    for k, v in paths.items():
        print(f"  {k}: {v}")
    print("WARNING: Synthetic data — do not present as real-world detection performance.")


if __name__ == "__main__":
    main()
