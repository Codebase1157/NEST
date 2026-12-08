"""Regression test — frozen splits must stay image-disjoint across datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


pytestmark = pytest.mark.regression


MANIFESTS = [
    Path("splits/ima_plus_plus/manifest.json"),
    Path("splits/isic2017/manifest.json"),
    Path("splits/isic2018/manifest.json"),
    Path("splits/ph2/manifest.json"),
    Path("splits/lidc_idri/manifest.json"),
]


@pytest.mark.parametrize("manifest_path", MANIFESTS)
def test_split_disjoint(manifest_path: Path) -> None:
    data = json.loads(manifest_path.read_text())
    seen: dict[str, str] = {}
    for split, ids in data["splits"].items():
        for i in ids:
            if i in seen and seen[i] != split:
                raise AssertionError(
                    f"Image {i} present in both {seen[i]} and {split}",
                )
            seen[i] = split
