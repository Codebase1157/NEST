"""Border-band calibration: ECE (15 bins) and Brier score."""

from __future__ import annotations

import numpy as np
import torch


def border_band_ece(
    probability_map: torch.Tensor,     # (H, W) in [0, 1]
    target_mask: torch.Tensor,         # (H, W) binary
    num_bins: int = 15,
    band_width_pixels: int = 20,
) -> float:
    """Expected calibration error restricted to a border band of the target mask.

    Pixels far from any border are trivially calibrated; the border band is
    where disagreement — and therefore calibration — matters.
    """
    band = _border_band(target_mask.cpu().numpy(), width=band_width_pixels)
    probs = probability_map.cpu().numpy()[band]
    tgts = target_mask.cpu().numpy()[band]
    if probs.size == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_ids = np.clip(np.digitize(probs, bin_edges) - 1, 0, num_bins - 1)
    ece = 0.0
    for b in range(num_bins):
        mask = bin_ids == b
        if not mask.any():
            continue
        conf = probs[mask].mean()
        acc = tgts[mask].mean()
        ece += (mask.mean()) * abs(conf - acc)
    return float(ece)


def brier_score(probability_map: torch.Tensor, target_mask: torch.Tensor,
                band_width_pixels: int | None = 20) -> float:
    if band_width_pixels is None:
        probs = probability_map.cpu().numpy()
        tgts = target_mask.cpu().numpy()
    else:
        band = _border_band(target_mask.cpu().numpy(), width=band_width_pixels)
        probs = probability_map.cpu().numpy()[band]
        tgts = target_mask.cpu().numpy()[band]
    return float(((probs - tgts) ** 2).mean())


def _border_band(mask: np.ndarray, width: int) -> np.ndarray:
    try:
        from scipy.ndimage import binary_dilation, binary_erosion
    except ImportError as exc:                                     # pragma: no cover
        raise ImportError("Border-band calibration requires scipy.") from exc
    outer = binary_dilation(mask.astype(bool), iterations=width)
    inner = binary_erosion(mask.astype(bool), iterations=width)
    return outer & ~inner
