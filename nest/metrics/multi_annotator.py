"""Multi-annotator metrics: GED, HM-IoU, personalised Dice, NVR."""

from __future__ import annotations

import numpy as np
import torch

from .segmentation import iou as _iou


def generalised_energy_distance(
    predicted: torch.Tensor,            # (K_p, H, W) binary
    target: torch.Tensor,               # (K_t, H, W) binary
    distance: str = "1_minus_iou",
) -> float:
    """Unbiased U-statistic estimator of the generalised energy distance."""
    def d(a: torch.Tensor, b: torch.Tensor) -> float:
        if distance == "1_minus_iou":
            return 1.0 - _iou(a, b)
        raise ValueError(f"Unknown distance {distance!r}")

    cross = _mean_pairwise(predicted, target, d)
    pp = _mean_pairwise(predicted, predicted, d, exclude_diagonal=True)
    tt = _mean_pairwise(target, target, d, exclude_diagonal=True)
    return float(max(2.0 * cross - pp - tt, 0.0))


def _mean_pairwise(a: torch.Tensor, b: torch.Tensor,
                   d, exclude_diagonal: bool = False) -> float:
    n, m = a.size(0), b.size(0)
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(m):
            if exclude_diagonal and i == j:
                continue
            total += d(a[i], b[j])
            count += 1
    return total / max(count, 1)


def hungarian_matched_iou(predicted: torch.Tensor, target: torch.Tensor) -> float:
    """Average IoU after Hungarian matching of predicted to target masks."""
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:                                     # pragma: no cover
        raise ImportError("Hungarian matching requires scipy.") from exc
    costs = np.zeros((predicted.size(0), target.size(0)))
    for i in range(predicted.size(0)):
        for j in range(target.size(0)):
            costs[i, j] = 1.0 - _iou(predicted[i], target[j])
    r, c = linear_sum_assignment(costs)
    return float(np.mean(1.0 - costs[r, c]))


def personalised_dice(
    per_annotator_predicted: dict[str, torch.Tensor],
    per_annotator_target: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Dice averaged within annotator, then across annotators."""
    from .segmentation import dice
    per_ann: dict[str, float] = {}
    for aid in per_annotator_predicted:
        if aid not in per_annotator_target:
            continue
        per_ann[aid] = dice(per_annotator_predicted[aid], per_annotator_target[aid])
    overall = float(np.mean(list(per_ann.values()))) if per_ann else float("nan")
    return {"overall": overall, **per_ann}


def nestedness_violation_rate(
    predicted: torch.Tensor,            # (A, H, W) binary, ordered by predicted area
) -> float:
    """Fraction of ordered-pair pixels inside the smaller but outside the larger mask."""
    areas = predicted.sum(dim=(-1, -2))
    order = torch.argsort(areas, descending=True)       # largest → smallest
    predicted = predicted[order]
    total_diff_pixels = 0
    total_symm_diff = 0
    for i in range(predicted.size(0) - 1):
        smaller = predicted[i + 1].bool()
        larger = predicted[i].bool()
        # Nestedness: smaller ⊆ larger. A violation is a pixel in smaller but not in larger.
        inside_smaller_outside_larger = (smaller & ~larger).sum().item()
        symm_diff = (smaller ^ larger).sum().item()
        total_diff_pixels += inside_smaller_outside_larger
        total_symm_diff += symm_diff
    if total_symm_diff == 0:
        return 0.0
    return float(total_diff_pixels / total_symm_diff)
