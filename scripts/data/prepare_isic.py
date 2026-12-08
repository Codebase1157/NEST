#!/usr/bin/env python3
"""Prepare an ISIC dataset (2017 or 2018) using the official splits."""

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
    images_root = Path(cfg["paths"]["images_root"])
    masks_root = Path(cfg["paths"]["masks_root"])
    metadata_path = Path(cfg["paths"]["metadata"])

    df = normalise_metadata(pd.read_csv(metadata_path))
    manifest_path = Path(cfg["split"]["manifest"])
    report = validate_manifest(manifest_path, images_root, masks_root)
    print(summarise_manifest(report))
    if not report.is_clean:
        return 2

    summary = {
        "dataset": cfg["dataset"]["name"],
        "total_images": int(df.shape[0]),
        "total_masks": report.total_masks,
        "split_sha256": report.split_sha256,
    }
    out = Path("data/manifests") / f"{cfg['dataset']['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
