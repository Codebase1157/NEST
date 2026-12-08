"""Coarse linear head.

Predicts a single-channel coarse mask that guides the soft-masked attention of
the Pattern Mining Module. Trained against the pixel-wise majority vote of
each image's masks (Sec. IV-F), with weighted cross-entropy + IoU.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearCoarseHead(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return coarse logits of shape ``(B, 1, H, W)``."""
        return self.block(features)
