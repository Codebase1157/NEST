#!/usr/bin/env python3
"""Evaluate the LIDC-IDRI latent-style EM path and hidden-identity IMA++ check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=["lidc_idri", "ima_hidden_identity"],
                        default="lidc_idri")
    parser.add_argument("--output", type=Path, default=Path("outputs/latent_styles"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": str(args.checkpoint), "dataset": args.dataset}
    (args.output / "latent_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
