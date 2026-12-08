"""Lightweight pixel decoder that fuses the four PVTv2 scales."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightPixelDecoder(nn.Module):
    """FPN-style fuse of PVTv2 features into a single-scale representation.

    The decoder matches the paper's declared design: lateral 1×1 projections
    into a common embedding width, additive top-down fusion with bilinear
    upsampling, and a small smoothing head. No attention, no deformable conv.
    """

    def __init__(self, in_channels: tuple[int, ...], embed_dim: int = 128,
                 norm: str = "layer_norm") -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.laterals = nn.ModuleList(
            nn.Conv2d(c, embed_dim, kernel_size=1) for c in in_channels
        )
        self.smoothing = nn.ModuleList(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1)
            for _ in in_channels
        )
        self.norm = _make_norm(norm, embed_dim)
        self.activation = nn.GELU()

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Fuse multi-scale features into a single ``(B, C, H/4, W/4)`` map."""
        # Project each scale into the common embedding width.
        laterals = [proj(f) for proj, f in zip(self.laterals, features, strict=True)]
        # Top-down fusion (coarse → fine).
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="bilinear", align_corners=False,
            )
        # Smooth each scale, then upsample all to the finest resolution.
        smoothed = [self.activation(smooth(lat))
                    for smooth, lat in zip(self.smoothing, laterals, strict=True)]
        target_hw = smoothed[0].shape[-2:]
        resized = [
            s if s.shape[-2:] == target_hw
            else F.interpolate(s, size=target_hw, mode="bilinear", align_corners=False)
            for s in smoothed
        ]
        fused = torch.stack(resized, dim=0).sum(dim=0)
        fused = self.norm(fused)
        return fused


def _make_norm(kind: str, channels: int) -> nn.Module:
    if kind == "layer_norm":
        return nn.GroupNorm(num_groups=1, num_channels=channels)
    if kind == "batch_norm":
        return nn.BatchNorm2d(channels)
    if kind == "identity":
        return nn.Identity()
    raise ValueError(f"Unknown norm '{kind}'.")
