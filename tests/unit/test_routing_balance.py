"""Unit tests for the batch-level routing balance loss."""

from __future__ import annotations

import torch

from nest.losses.routing_regularisation import routing_balance_loss


def test_minimum_at_uniform_routing() -> None:
    B, K, H, W = 2, 8, 16, 16
    uniform = torch.full((B, K, H, W), 1.0 / K)
    loss = routing_balance_loss(uniform).item()
    assert abs(loss - 1.0) < 1e-6


def test_higher_when_one_attribute_dominates() -> None:
    B, K, H, W = 2, 8, 16, 16
    peaked = torch.zeros(B, K, H, W)
    peaked[:, 0] = 1.0
    uniform = torch.full((B, K, H, W), 1.0 / K)
    assert routing_balance_loss(peaked).item() > routing_balance_loss(uniform).item()
