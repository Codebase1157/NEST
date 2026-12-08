#!/usr/bin/env python3
"""Regenerate every paper figure from released per-image predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nest.visualization.figures import reproduce_paper_figures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-root", type=Path, default=Path("reports/predictions"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures"))
    parser.add_argument("--only", nargs="+", type=str, default=None)
    args = parser.parse_args()
    produced = reproduce_paper_figures(args.predictions_root, args.output, args.only)
    for p in produced:
        print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
