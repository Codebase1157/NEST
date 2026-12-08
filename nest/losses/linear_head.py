"""Coarse linear head objective: weighted CE + IoU against pixel-majority vote."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def linear_head_loss(
    coarse_logits: torch.Tensor,        # (B, 1, H, W)
    masks: torch.Tensor,                # (B, A, H, W)
    mask_valid: torch.Tensor,           # (B, A)
    ce_weight: float = 1.0,
    iou_weight: float = 1.0,
) -> torch.Tensor:
    target = _pixel_majority_vote(masks, mask_valid)
    bce = F.binary_cross_entropy_with_logits(coarse_logits.squeeze(1), target)
    pred = torch.sigmoid(coarse_logits.squeeze(1))
    intersection = (pred * target).sum(dim=(-1, -2))
    union = pred.sum(dim=(-1, -2)) + target.sum(dim=(-1, -2)) - intersection
    iou = (intersection + 1.0) / (union + 1.0)
    return ce_weight * bce + iou_weight * (1.0 - iou.mean())


def _pixel_majority_vote(masks: torch.Tensor, mask_valid: torch.Tensor) -> torch.Tensor:
    """Pixel-wise majority vote across valid annotator masks."""
    valid = mask_valid.view(mask_valid.size(0), mask_valid.size(1), 1, 1).to(masks.dtype)
    counts = (masks * valid).sum(dim=1)
    denom = valid.sum(dim=1).clamp_min(1.0)
    return (counts / denom > 0.5).to(masks.dtype)
