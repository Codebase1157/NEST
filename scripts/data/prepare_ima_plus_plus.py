#!/usr/bin/env python3
"""Prepare IMA++ for NEST.

Validates raw images/masks, builds a metadata manifest, preserves stable
annotator IDs and refuses to proceed if any image-level invariant fails.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

from nest.data.manifest import summarise_manifest, validate_manifest
from nest.data.metadata import normalise_metadata

logger = logging.getLogger("nest.prepare_ima_plus_plus")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, default=Path("splits/ima_plus_plus/manifest.json"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    images_root = Path(cfg["paths"]["images_root"])
    masks_root = Path(cfg["paths"]["masks_root"])
    metadata_path = Path(cfg["paths"]["metadata"])

    if not metadata_path.exists():
        logger.error("Metadata CSV not found: %s", metadata_path)
        return 1

    logger.info("Reading metadata from %s", metadata_path)
    df = normalise_metadata(pd.read_csv(metadata_path))
    if "image_id" not in df.columns:
        logger.error("metadata.csv must contain an 'image_id' column.")
        return 1

    logger.info("Validating manifest ...")
    report = validate_manifest(args.out_manifest, images_root, masks_root)
    print(summarise_manifest(report))

    if not report.is_clean:
        logger.error("Manifest validation FAILED — refusing to proceed.")
        return 2

    summary = {
        "dataset": "ima_plus_plus",
        "total_images": int(df.shape[0]),
        "total_masks": report.total_masks,
        "annotators": sorted({a for row in df["annotator_ids"].astype(str).str.split(";") for a in row if a}),
        "split_sha256": report.split_sha256,
    }
    Path("data/manifests").mkdir(parents=True, exist_ok=True)
    Path("data/manifests/ima_plus_plus.json").write_text(json.dumps(summary, indent=2))
    logger.info("Wrote data/manifests/ima_plus_plus.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
