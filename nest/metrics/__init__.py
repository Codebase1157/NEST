"""Metrics subpackage."""
from __future__ import annotations

from .segmentation import dice, iou, hd95
from .multi_annotator import generalised_energy_distance, hungarian_matched_iou, \
    personalised_dice, nestedness_violation_rate
from .calibration import border_band_ece, brier_score
from .uncertainty import semi_synthetic_auroc, repeat_annotation_correlation
from .statistics import (
    paired_wilcoxon,
    rank_biserial,
    holm_bonferroni,
    benjamini_hochberg,
    tost_dice,
    bca_bootstrap_ci,
)

__all__ = [
    "dice", "iou", "hd95",
    "generalised_energy_distance", "hungarian_matched_iou",
    "personalised_dice", "nestedness_violation_rate",
    "border_band_ece", "brier_score",
    "semi_synthetic_auroc", "repeat_annotation_correlation",
    "paired_wilcoxon", "rank_biserial",
    "holm_bonferroni", "benjamini_hochberg",
    "tost_dice", "bca_bootstrap_ci",
]
