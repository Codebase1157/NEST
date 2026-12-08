"""Manifest validation — file existence, alignment, duplicates, leakage."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from PIL import Image


@dataclass(slots=True)
class ManifestReport:
    path: Path
    total_images: int = 0
    total_masks: int = 0
    duplicates: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    alignment_mismatches: list[str] = field(default_factory=list)
    leakage: list[str] = field(default_factory=list)
    split_sha256: str = ""

    @property
    def is_clean(self) -> bool:
        return not any([self.duplicates, self.missing_files,
                        self.alignment_mismatches, self.leakage])

    def to_json(self) -> str:
        return json.dumps({
            "path": str(self.path),
            "total_images": self.total_images,
            "total_masks": self.total_masks,
            "duplicates": self.duplicates,
            "missing_files": self.missing_files,
            "alignment_mismatches": self.alignment_mismatches,
            "leakage": self.leakage,
            "split_sha256": self.split_sha256,
            "is_clean": self.is_clean,
        }, indent=2)


def validate_manifest(manifest_path: str | Path,
                      images_root: str | Path,
                      masks_root: str | Path,
                      ) -> ManifestReport:
    """Run a full integrity sweep over a frozen split manifest.

    The returned report fails closed: ``is_clean`` is True only when no
    duplicate ID, no missing file, no shape mismatch and no cross-split
    leakage was found.
    """
    manifest_path = Path(manifest_path)
    data = json.loads(manifest_path.read_text())
    report = ManifestReport(path=manifest_path)
    report.split_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    all_ids: dict[str, str] = {}
    for split_name, ids in data["splits"].items():
        report.total_images += len(ids)
        for image_id in ids:
            if image_id in all_ids and all_ids[image_id] != split_name:
                report.leakage.append(f"{image_id}: {all_ids[image_id]} ↔ {split_name}")
            all_ids[image_id] = split_name
            img_path = Path(images_root) / f"{image_id}.jpg"
            if not img_path.exists():
                img_path = Path(images_root) / f"{image_id}.png"
            if not img_path.exists():
                report.missing_files.append(str(img_path))
                continue
            # Alignment check — compare image and mask shape.
            try:
                with Image.open(img_path) as im:
                    ih, iw = im.height, im.width
                mask_glob = list(Path(masks_root).glob(f"{image_id}*.png"))
                report.total_masks += len(mask_glob)
                for mp in mask_glob:
                    with Image.open(mp) as mm:
                        if (mm.height, mm.width) != (ih, iw):
                            report.alignment_mismatches.append(str(mp))
            except OSError as exc:
                report.missing_files.append(f"{image_id}: {exc}")
    # Duplicate ID sweep.
    seen: set[str] = set()
    for ids in data["splits"].values():
        for i in ids:
            if i in seen:
                report.duplicates.append(i)
            seen.add(i)
    return report


def summarise_manifest(report: ManifestReport) -> str:
    lines = [f"Manifest : {report.path}", f"Status   : {'CLEAN' if report.is_clean else 'DIRTY'}",
             f"Images   : {report.total_images}", f"Masks    : {report.total_masks}"]
    if report.duplicates:
        lines.append(f"Duplicates : {len(report.duplicates)} (showing up to 5)")
        lines.extend(f"    {d}" for d in report.duplicates[:5])
    if report.missing_files:
        lines.append(f"Missing   : {len(report.missing_files)} (showing up to 5)")
        lines.extend(f"    {m}" for m in report.missing_files[:5])
    if report.leakage:
        lines.append(f"Leakage   : {len(report.leakage)} (showing up to 5)")
        lines.extend(f"    {l}" for l in report.leakage[:5])
    return "\n".join(lines)


__all__ = ["ManifestReport", "validate_manifest", "summarise_manifest"]

# Unused import suppression for mypy strict-ish mode:
_ = pd  # pandas is imported in case metadata CSVs need parsing.
