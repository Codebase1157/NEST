"""Dataset readers for the five benchmarks.

Each dataset returns a dict with the following keys:

- ``image``           : (3, H, W) float tensor, normalised.
- ``masks``           : (J, H, W) binary tensor; J padded to ``per_image_max_masks``.
- ``mask_valid``      : (J,)      bool; True for the J real masks, False for padding.
- ``annotator_ids``   : (J,)      str; "" for padded slots.
- ``diagnosis``       : str
- ``image_id``        : str
- ``meta``            : free-form dict (component count, satellite flag, Fitzpatrick…)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import MultiMaskSafeTransform, standard_eval_transform


class _BaseDermDataset(Dataset):
    """Shared reader for RGB dermoscopy images with 2-D binary masks."""

    def __init__(self, images_root: str | Path, masks_root: str | Path,
                 split_ids: list[str], transform: MultiMaskSafeTransform | None,
                 metadata: pd.DataFrame | None = None,
                 per_image_max_masks: int = 5) -> None:
        self.images_root = Path(images_root)
        self.masks_root = Path(masks_root)
        self.split_ids = list(split_ids)
        self.transform = transform or standard_eval_transform()
        self.metadata = metadata
        self.per_image_max_masks = per_image_max_masks

    def __len__(self) -> int:
        return len(self.split_ids)

    def _read_image(self, image_id: str) -> np.ndarray:
        img_path = self.images_root / f"{image_id}.jpg"
        if not img_path.exists():
            img_path = self.images_root / f"{image_id}.png"
        return np.asarray(Image.open(img_path).convert("RGB"))

    def _read_masks(self, image_id: str) -> list[tuple[str, np.ndarray]]:
        """Return a list of (annotator_id, mask) tuples for one image."""
        raise NotImplementedError

    def _row_metadata(self, image_id: str) -> dict[str, Any]:
        if self.metadata is None:
            return {}
        rows = self.metadata.loc[self.metadata["image_id"] == image_id]
        if rows.empty:
            return {}
        return rows.iloc[0].to_dict()

    def __getitem__(self, idx: int) -> dict[str, Any]:
        image_id = self.split_ids[idx]
        image = self._read_image(image_id)
        raw_masks = self._read_masks(image_id)
        if len(raw_masks) > self.per_image_max_masks:
            raise RuntimeError(f"Image {image_id}: more masks than configured maximum.")

        annotator_ids = [aid for aid, _ in raw_masks]
        masks = [m for _, m in raw_masks]
        image_t, masks_t = self.transform(image, masks)

        # Pad masks to per_image_max_masks.
        J, Jmax = masks_t.shape[0], self.per_image_max_masks
        mask_valid = torch.zeros(Jmax, dtype=torch.bool)
        mask_valid[:J] = True
        if J < Jmax:
            pad = torch.zeros(Jmax - J, *masks_t.shape[1:], dtype=masks_t.dtype)
            masks_t = torch.cat([masks_t, pad], dim=0)
            annotator_ids = annotator_ids + [""] * (Jmax - J)

        meta = self._row_metadata(image_id)
        return {
            "image_id": image_id,
            "image": image_t,
            "masks": masks_t,
            "mask_valid": mask_valid,
            "annotator_ids": annotator_ids,
            "diagnosis": meta.get("diagnosis", "unknown"),
            "meta": meta,
        }


# -----------------------------------------------------------------------------
# IMA++ — primary multi-annotator benchmark.
# -----------------------------------------------------------------------------
class IMAPlusPlusDataset(_BaseDermDataset):
    """IMA++ reader. 2,394 images × 2–5 masks × 15 identified annotators."""

    def _read_masks(self, image_id: str) -> list[tuple[str, np.ndarray]]:
        row = self._row_metadata(image_id)
        annotator_ids: list[str] = str(row.get("annotator_ids", "")).split(";")
        annotator_ids = [a for a in annotator_ids if a]
        masks: list[tuple[str, np.ndarray]] = []
        for aid in annotator_ids:
            mask_path = self.masks_root / f"{image_id}_{aid}.png"
            if not mask_path.exists():
                continue
            m = np.asarray(Image.open(mask_path).convert("L")) > 127
            masks.append((aid, m.astype(np.uint8)))
        return masks


# -----------------------------------------------------------------------------
# ISIC 2017 / 2018 / PH2 — single-mask datasets, treated as one annotator each.
# -----------------------------------------------------------------------------
class _SingleMaskDataset(_BaseDermDataset):
    _ANNOTATOR_ID = "default"

    def __init__(self, *args: Any, per_image_max_masks: int = 1, **kwargs: Any) -> None:
        super().__init__(*args, per_image_max_masks=per_image_max_masks, **kwargs)

    def _read_masks(self, image_id: str) -> list[tuple[str, np.ndarray]]:
        mask_path = self.masks_root / f"{image_id}_segmentation.png"
        if not mask_path.exists():
            mask_path = self.masks_root / f"{image_id}.png"
        m = np.asarray(Image.open(mask_path).convert("L")) > 127
        return [(self._ANNOTATOR_ID, m.astype(np.uint8))]


class ISIC2017Dataset(_SingleMaskDataset):
    _ANNOTATOR_ID = "isic2017"


class ISIC2018Dataset(_SingleMaskDataset):
    _ANNOTATOR_ID = "isic2018"


class PH2Dataset(_SingleMaskDataset):
    _ANNOTATOR_ID = "ph2"


# -----------------------------------------------------------------------------
# LIDC-IDRI — 2-D axial crops, anonymous readers.
# -----------------------------------------------------------------------------
class LIDCIDRIDataset(_BaseDermDataset):
    """LIDC-IDRI 2-D crop reader. Up to 4 masks per crop."""

    def _read_masks(self, image_id: str) -> list[tuple[str, np.ndarray]]:
        masks: list[tuple[str, np.ndarray]] = []
        for j in range(4):
            mask_path = self.masks_root / f"{image_id}_r{j}.png"
            if not mask_path.exists():
                continue
            m = np.asarray(Image.open(mask_path).convert("L")) > 127
            # Anonymous → ID is a per-mask index, never the radiologist's real ID.
            masks.append((f"anon_{j}", m.astype(np.uint8)))
        return masks
