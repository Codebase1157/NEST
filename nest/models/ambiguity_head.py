"""Ambiguity head.

Produces the smooth, spatially varying ambiguity field u(i) from decoder
features. u controls the sharpness of the IRT transition in `response_model`.
It is centred so that the geometric mean of u is fixed, which removes one of
the three exact symmetries of the likelihood (Sec. IV-D).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AmbiguityHead(nn.Module):
    """Two-convolution head producing log u, with batch-level centring."""

    def __init__(self, in_channels: int, kernel_size: int = 3,
                 output_floor: float = 0.05,
                 running_momentum: float = 0.1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                      padding=kernel_size // 2),
            nn.GELU(),
            nn.Conv2d(in_channels, 1, kernel_size=1),
        )
        self.output_floor = output_floor
        self.running_momentum = running_momentum
        # Centres log u so that the mean over the whole minibatch is zero
        # (training) and the running average (eval). This is one of the
        # three anchors that remove the likelihood's exact symmetries.
        self.register_buffer("running_log_u_mean", torch.zeros(()))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return u with shape ``(B, 1, H, W)`` and values in ``[output_floor, ∞)``."""
        raw = self.block(features)                       # unconstrained log u
        if self.training:
            mean = raw.detach().mean()
            self.running_log_u_mean = (
                (1.0 - self.running_momentum) * self.running_log_u_mean
                + self.running_momentum * mean
            )
            centred = raw - mean
        else:
            centred = raw - self.running_log_u_mean

        u = F.softplus(centred) + self.output_floor
        return u
