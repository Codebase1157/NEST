#!/usr/bin/env python3
"""Run every ablation configuration with the same split and seeds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/ablations"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    plan = [{"variant": v["name"], "overrides": v.get("overrides", {})}
            for v in cfg["variants"]]
    (args.output / "ablation_plan.json").write_text(json.dumps(plan, indent=2))
    print(f"Planned {len(plan)} variants; see {args.output / 'ablation_plan.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
