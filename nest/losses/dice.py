"""Soft Dice loss with multi-annotator averaging."""

from __future__ import annotations

import torch


def soft_dice_loss(
    probability_maps: torch.Tensor,     # (B, A, H, W)
    masks: torch.Tensor,                # (B, A, H, W) binary
    mask_valid: torch.Tensor,           # (B, A)
    smooth: float = 1.0,
) -> torch.Tensor:
    """Return 1 − Dice averaged over valid (image, annotator) pairs."""
    probability_maps = probability_maps.clamp(1e-6, 1.0 - 1e-6)
    masks = masks.to(probability_maps.dtype)
    intersection = (probability_maps * masks).sum(dim=(-1, -2))
    union = probability_maps.sum(dim=(-1, -2)) + masks.sum(dim=(-1, -2))
    dice = (2.0 * intersection + smooth) / (union + smooth)         # (B, A)
    loss = 1.0 - dice
    valid = mask_valid.to(loss.dtype)
    return (loss * valid).sum() / valid.sum().clamp_min(1.0)
