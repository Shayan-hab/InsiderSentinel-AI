#!/usr/bin/env python3
"""Helper for CERT dataset acquisition.

The CERT Insider Threat Test Dataset requires manual download from KiltHub
due to license/access requirements:

  https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247

This script validates local archives and extracts them into data/raw/cert.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data.ingestion.cert_adapter import CERTDatasetAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract/validate CERT dataset archive")
    parser.add_argument("--archive", type=str, help="Path to downloaded CERT zip/tar archive")
    parser.add_argument("--dest", type=str, default="data/raw/cert")
    parser.add_argument("--version", type=str, default="r4.2")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    if not args.archive:
        print(
            "CERT dataset must be downloaded manually from:\n"
            "  https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247\n\n"
            "After download, re-run:\n"
            "  python scripts/download_dataset.py --archive /path/to/cert.zip\n\n"
            "Until then, use synthetic demonstration mode:\n"
            "  python scripts/generate_synthetic_data.py\n"
            "  python scripts/train_models.py --synthetic\n"
        )
        return

    adapter = CERTDatasetAdapter(dest, version=args.version)
    adapter.extract_archive(args.archive, dest=dest)
    summary = adapter.inspect()
    print("Dataset ready. Summary:")
    for k, v in summary.to_dict().items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
