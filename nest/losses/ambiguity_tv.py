"""Anisotropic total variation on log u, with a small epsilon for smoothness."""

from __future__ import annotations

import torch


def total_variation_log_u(u: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """TV(log u) over a batched (B, 1, H, W) tensor."""
    log_u = (u.clamp_min(1e-6)).log()
    dx = log_u[..., :, 1:] - log_u[..., :, :-1]
    dy = log_u[..., 1:, :] - log_u[..., :-1, :]
    return (dx.abs() + epsilon).mean() + (dy.abs() + epsilon).mean()
