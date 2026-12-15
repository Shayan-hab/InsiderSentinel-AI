#!/usr/bin/env python3
"""Inspect CERT dataset structure and write a summary report."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.ingestion.cert_adapter import CERTDatasetAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect CERT Insider Threat dataset")
    parser.add_argument("--path", type=str, default="data/raw/cert")
    parser.add_argument("--version", type=str, default="r4.2")
    parser.add_argument("--output", type=str, default="data/processed/cert_summary.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    adapter = CERTDatasetAdapter(args.path, version=args.version)
    summary = adapter.inspect()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(summary.to_dict(), fh, indent=2)
    print(json.dumps(summary.to_dict(), indent=2))
    print(f"\nSummary written to {out}")


if __name__ == "__main__":
    main()
