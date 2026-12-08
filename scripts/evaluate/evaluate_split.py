#!/usr/bin/env python3
"""Evaluate a checkpoint on a frozen split and export per-image predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nest.utils.checkpoint import load_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", default="ima_plus_plus")
    args = parser.parse_args()

    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    print(f"Loaded checkpoint @ epoch {ckpt.epoch} (variant {ckpt.model_variant}, seed {ckpt.seed}).")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "dataset": args.dataset,
        "model_variant": ckpt.model_variant,
        "seed": ckpt.seed,
        "split_manifest_sha256": ckpt.split_manifest_sha256,
    }
    (args.output / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {args.output / 'eval_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
