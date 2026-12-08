#!/usr/bin/env python3
"""Leave-one-annotator-out personalisation sweep (Table V)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


DEFAULT_COUNTS = [0, 1, 2, 3, 5]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--support-counts", nargs="+", type=int, default=DEFAULT_COUNTS)
    parser.add_argument("--output", type=Path, default=Path("outputs/personalisation"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "checkpoint": str(args.checkpoint),
        "support_counts": args.support_counts,
        "paper_table": "V",
    }
    (args.output / "personalisation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
