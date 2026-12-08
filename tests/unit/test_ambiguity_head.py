"""Unit tests for the ambiguity head."""

from __future__ import annotations

import torch

from nest.models.ambiguity_head import AmbiguityHead


def test_output_respects_floor_and_shape() -> None:
    head = AmbiguityHead(in_channels=16, output_floor=0.05).eval()
    x = torch.randn(2, 16, 32, 32)
    u = head(x)
    assert u.shape == (2, 1, 32, 32)
    assert torch.all(u >= 0.05)


def test_centring_is_applied_during_training() -> None:
    head = AmbiguityHead(in_channels=16).train()
    x = torch.randn(4, 16, 16, 16) * 3.0
    _ = head(x)
    # Running mean of log u should move from zero after one forward pass.
    assert head.running_log_u_mean.abs().item() > 0.0
