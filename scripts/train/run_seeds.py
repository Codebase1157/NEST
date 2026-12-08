#!/usr/bin/env python3
"""Run the five manuscript seeds in isolated output directories."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_SEEDS = [17, 42, 97, 131, 2024]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", choices=["nest1", "nest2"], default="nest2")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for seed in args.seeds:
        cmd = [
            sys.executable, "scripts/train/train.py",
            "--config", str(args.config),
            "--model", args.model,
            "--seed", str(seed),
        ]
        print(" ".join(cmd))
        if args.dry_run:
            continue
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"seed {seed} FAILED with rc={rc}")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
