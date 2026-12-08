"""Dataset subpackage — readers, transforms, manifests, splits, metadata."""
from __future__ import annotations

from .datasets import (
    IMAPlusPlusDataset,
    ISIC2017Dataset,
    ISIC2018Dataset,
    PH2Dataset,
    LIDCIDRIDataset,
)
from .transforms import (
    MultiMaskSafeTransform,
    standard_train_transform,
    standard_eval_transform,
)
from .manifest import validate_manifest, ManifestReport
from .collate import multi_rater_collate
from .splits import load_split, verify_split_integrity
from .metadata import normalise_metadata

__all__ = [
    "IMAPlusPlusDataset",
    "ISIC2017Dataset",
    "ISIC2018Dataset",
    "PH2Dataset",
    "LIDCIDRIDataset",
    "MultiMaskSafeTransform",
    "standard_train_transform",
    "standard_eval_transform",
    "validate_manifest",
    "ManifestReport",
    "multi_rater_collate",
    "load_split",
    "verify_split_integrity",
    "normalise_metadata",
]
