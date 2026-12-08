"""Per-annotator Bernoulli negative log-likelihood (Eq. (3))."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def annotator_likelihood_loss(
    probability_maps: torch.Tensor,     # (B, A, H, W) σ((φ − b)/su)
    masks: torch.Tensor,                # (B, A, H, W) binary observations
    mask_valid: torch.Tensor,           # (B, A)        1 for real masks
    boundary_weights: torch.Tensor | None = None,  # (B, 1, H, W) ≥ 1
) -> torch.Tensor:
    """Weighted BCE averaged over valid (annotator, image, pixel) triples."""
    probability_maps = probability_maps.clamp(1e-6, 1.0 - 1e-6)
    per_pixel_nll = F.binary_cross_entropy(
        probability_maps, masks.to(probability_maps.dtype), reduction="none",
    )                                         # (B, A, H, W)
    if boundary_weights is not None:
        per_pixel_nll = per_pixel_nll * boundary_weights
    # Average over spatial dims, then over annotator slots, respecting mask_valid.
    per_annotator_nll = per_pixel_nll.mean(dim=(-1, -2))     # (B, A)
    valid = mask_valid.to(per_annotator_nll.dtype)
    denom = valid.sum().clamp_min(1.0)
    return (per_annotator_nll * valid).sum() / denom
