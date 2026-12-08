"""Standard segmentation metrics: Dice, IoU, HD95."""

from __future__ import annotations

import numpy as np
import torch


def dice(prediction: torch.Tensor, target: torch.Tensor,
         empty_mask_both_zero: float = 1.0) -> float:
    pred = (prediction > 0.5).float()
    tgt = (target > 0.5).float()
    if pred.sum() == 0 and tgt.sum() == 0:
        return float(empty_mask_both_zero)
    intersection = (pred * tgt).sum()
    return float(2.0 * intersection / (pred.sum() + tgt.sum()))


def iou(prediction: torch.Tensor, target: torch.Tensor,
        empty_mask_both_zero: float = 1.0) -> float:
    pred = (prediction > 0.5).float()
    tgt = (target > 0.5).float()
    if pred.sum() == 0 and tgt.sum() == 0:
        return float(empty_mask_both_zero)
    intersection = (pred * tgt).sum()
    union = pred.sum() + tgt.sum() - intersection
    return float(intersection / union.clamp_min(1.0))


def hd95(prediction: torch.Tensor, target: torch.Tensor,
         empty_mask_both_zero: float = 0.0) -> float:
    """95th-percentile Hausdorff distance between two binary masks."""
    pred = (prediction > 0.5).cpu().numpy().astype(np.uint8)
    tgt = (target > 0.5).cpu().numpy().astype(np.uint8)
    if pred.sum() == 0 and tgt.sum() == 0:
        return float(empty_mask_both_zero)
    if pred.sum() == 0 or tgt.sum() == 0:
        return float("inf")
    # Avoid a hard scipy dependency for a simple metric — use edge distances.
    dists_p_to_t = _directed_edge_distance(pred, tgt)
    dists_t_to_p = _directed_edge_distance(tgt, pred)
    both = np.concatenate([dists_p_to_t, dists_t_to_p])
    return float(np.percentile(both, 95))


def _directed_edge_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from every edge pixel of ``a`` to the nearest edge pixel of ``b``."""
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError as exc:                                      # pragma: no cover
        raise ImportError("HD95 requires scipy; install it with `pip install scipy`.") from exc
    edges_a = a - _erode(a)
    edges_b = b - _erode(b)
    if edges_a.sum() == 0 or edges_b.sum() == 0:
        return np.array([0.0])
    dt = distance_transform_edt(1 - edges_b)
    return dt[edges_a.astype(bool)]


def _erode(a: np.ndarray) -> np.ndarray:
    try:
        from scipy.ndimage import binary_erosion
    except ImportError as exc:                                      # pragma: no cover
        raise ImportError("HD95 requires scipy; install it with `pip install scipy`.") from exc
    return binary_erosion(a).astype(np.uint8)
