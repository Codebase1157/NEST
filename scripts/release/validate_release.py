#!/usr/bin/env python3
"""Release gate — refuse to tag a release unless every required artefact is present."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


REQUIRED = {
    "configs": [
        "configs/model/nest1.yaml",
        "configs/model/nest2.yaml",
        "configs/experiments/ima_main.yaml",
        "configs/experiments/ablation.yaml",
        "configs/experiments/lidc_latent.yaml",
        "configs/evaluation/metrics.yaml",
    ],
    "tables": [
        "reports/tables/table_iv.csv",
        "reports/tables/table_vi.csv",
        "reports/tables/table_vii.csv",
        "reports/tables/provenance.json",
    ],
    "splits": [
        "splits/ima_plus_plus/manifest.json",
        "splits/isic2017/manifest.json",
        "splits/isic2018/manifest.json",
        "splits/ph2/manifest.json",
        "splits/lidc_idri/manifest.json",
    ],
    "docs": [
        "docs/method/method_overview.md",
        "docs/experiments/experiment_protocol.md",
        "docs/experiments/preregistration.md",
        "docs/model_cards/nest2_card.md",
        "docs/model_cards/checkpoint_format.md",
    ],
    "top_level": [
        "README.md", "LICENSE", "CITATION.cff",
        "CONTRIBUTING.md", "CODE_OF_CONDUCT.md",
        "SECURITY.md", "CHANGELOG.md",
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--report", type=Path, default=Path("reports/release_check.json"))
    args = parser.parse_args()

    missing: list[str] = []
    checksums: dict[str, str] = {}
    for _group, paths in REQUIRED.items():
        for rel in paths:
            full = args.repo_root / rel
            if not full.exists():
                missing.append(rel)
                continue
            checksums[rel] = hashlib.sha256(full.read_bytes()).hexdigest()

    report = {
        "missing": missing,
        "checksums": checksums,
        "release_ready": not missing,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    if missing:
        print("RELEASE NOT READY — missing required artefacts:")
        for m in missing:
            print("  ", m)
        return 2
    print("Release looks complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
