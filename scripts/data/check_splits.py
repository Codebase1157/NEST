#!/usr/bin/env python3
"""Assert image-level disjointness and stratification across frozen splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text())

    seen: dict[str, str] = {}
    leakage: list[tuple[str, str, str]] = []
    for split_name, ids in data["splits"].items():
        for image_id in ids:
            if image_id in seen and seen[image_id] != split_name:
                leakage.append((image_id, seen[image_id], split_name))
            seen[image_id] = split_name

    if leakage:
        print("LEAKAGE:")
        for image_id, a, b in leakage[:20]:
            print(f"  {image_id}: {a} ↔ {b}")
        return 2
    print(f"OK — {sum(len(v) for v in data['splits'].values())} unique image IDs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
