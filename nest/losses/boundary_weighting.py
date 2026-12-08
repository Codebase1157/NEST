"""Boundary distance weights ω(i) = 1 + α · exp(−d(i)/τ_b).

Computed on the union of every annotator's mask-border for each image. The
constants α = 3 and τ_b = 10 pixels (at 352×352) are those used for the
headline results; see ``configs/training/losses.yaml``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def boundary_distance_weights(
    masks: torch.Tensor,            # (B, A, H, W) binary
    mask_valid: torch.Tensor,       # (B, A)
    alpha: float = 3.0,
    tau_b: float = 10.0,
    dilations: int = 32,
) -> torch.Tensor:
    """Return ``(B, 1, H, W)`` boundary weights.

    Computes an approximate Euclidean distance transform by iterated 3×3 max
    pooling on the mask-border indicator; this avoids a scipy dependency on
    GPU. The approximation saturates at ``dilations`` pixels, which is larger
    than the characteristic band width ``τ_b``.
    """
    B, A, H, W = masks.shape
    # Build the border indicator across valid annotator masks.
    valid = mask_valid.view(B, A, 1, 1).to(masks.dtype)
    border = _mask_border_union(masks, valid)                     # (B, 1, H, W)
    # Iterated max pool to approximate the distance transform.
    dist = _approx_distance_transform(border, dilations)
    return 1.0 + alpha * torch.exp(-dist / tau_b)


def _mask_border_union(masks: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    kernel = torch.ones(1, 1, 3, 3, device=masks.device, dtype=masks.dtype)
    masks_v = masks * valid                                        # (B, A, H, W)
    masks_u = masks_v.max(dim=1, keepdim=True).values              # (B, 1, H, W)
    dilated = F.conv2d(masks_u, kernel, padding=1).clamp_max(1.0)
    eroded = 1.0 - F.conv2d(1.0 - masks_u, kernel, padding=1).clamp_max(1.0)
    return (dilated - eroded).clamp(0.0, 1.0)


def _approx_distance_transform(border: torch.Tensor, max_dist: int) -> torch.Tensor:
    """Return pixel distance to the nearest border pixel, clipped to ``max_dist``."""
    dist = torch.where(border > 0.5,
                        torch.zeros_like(border),
                        torch.full_like(border, float(max_dist)))
    for step in range(1, max_dist + 1):
        pooled = -F.max_pool2d(-dist, kernel_size=3, stride=1, padding=1) + 1.0
        dist = torch.minimum(dist, pooled)
    return dist.clamp_max(float(max_dist))
