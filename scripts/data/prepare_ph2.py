#!/usr/bin/env python3
"""Prepare PH2 (external test set)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from nest.data.manifest import summarise_manifest, validate_manifest
from nest.data.metadata import normalise_metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    df = normalise_metadata(pd.read_csv(cfg["paths"]["metadata"]))
    report = validate_manifest(cfg["split"]["manifest"],
                                cfg["paths"]["images_root"], cfg["paths"]["masks_root"])
    print(summarise_manifest(report))
    if not report.is_clean:
        return 2

    summary = {
        "dataset": "ph2",
        "total_images": int(df.shape[0]),
        "role": "external_test_only",
        "split_sha256": report.split_sha256,
    }
    Path("data/manifests").mkdir(parents=True, exist_ok=True)
    Path("data/manifests/ph2.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
