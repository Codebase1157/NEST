"""Multi-rater collate — pad variable numbers of masks with valid-mask flags."""

from __future__ import annotations

from typing import Any

import torch


def multi_rater_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate a list of per-image dicts into a batched dict.

    Missing masks are **never** converted to zero masks; they stay padded and
    the ``mask_valid`` mask records which slots are real.
    """
    images = torch.stack([item["image"] for item in batch], dim=0)      # (B, 3, H, W)
    masks = torch.stack([item["masks"] for item in batch], dim=0)       # (B, J, H, W)
    mask_valid = torch.stack([item["mask_valid"] for item in batch], dim=0)  # (B, J)

    annotator_ids = [item["annotator_ids"] for item in batch]
    image_ids = [item["image_id"] for item in batch]
    diagnoses = [item["diagnosis"] for item in batch]
    meta = [item["meta"] for item in batch]

    return {
        "image_ids": image_ids,
        "images": images,
        "masks": masks,
        "mask_valid": mask_valid,
        "annotator_ids": annotator_ids,
        "diagnoses": diagnoses,
        "meta": meta,
    }
