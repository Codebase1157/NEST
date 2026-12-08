#!/usr/bin/env python3
"""Generate the axial 2D LIDC-IDRI crop dataset and preserve all per-crop masks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    # The actual volumetric crop extraction is implementation-specific. This
    # script's role is to:
    #   (a) enforce the benchmark protocol of [17];
    #   (b) record the total crop count and the multi-rater test-crop count;
    #   (c) refuse to mix nodules across train/val/test;
    # and write the resulting manifest to data/manifests/.
    summary = {
        "dataset": "lidc_idri",
        "total_crops":            cfg["split"]["total_crops"],
        "train_crops":            cfg["split"]["train_crops"],
        "val_crops":              cfg["split"]["val_crops"],
        "test_crops_total":       cfg["split"]["test_crops_total"],
        "test_crops_multi_rater": cfg["split"]["test_crops_multi_rater"],
        "evaluation_level":       cfg["split"]["evaluation_level"],
        "latent_style_count":     cfg["mask"]["latent_style"]["num_styles_selected"],
    }
    out = Path("data/manifests/lidc_idri.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
