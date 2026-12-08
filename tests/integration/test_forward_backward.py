"""Integration test: synthetic multi-rater batch through forward, loss, backward."""

from __future__ import annotations

import pytest
import torch

from nest.losses import (
    annotator_likelihood_loss,
    prototype_decorrelation_loss,
    routing_balance_loss,
    soft_dice_loss,
    total_variation_log_u,
)


@pytest.mark.slow
def test_synthetic_multi_rater_one_step() -> None:
    torch.manual_seed(0)
    B, A, H, W, K = 2, 3, 32, 32, 8

    # Trainable stand-ins for the three heads.
    phi = torch.randn(B, 1, H, W, requires_grad=True)
    u_raw = torch.rand(B, 1, H, W, requires_grad=True)
    u = u_raw + 0.1
    routing_raw = torch.randn(B, K, H, W, requires_grad=True)
    routing = torch.softmax(routing_raw, dim=1)
    prototypes = torch.randn(K, 32, requires_grad=True)

    b = torch.tensor([[-0.5, 0.0, 0.5]] * B, requires_grad=True)
    s = torch.ones(B, A, requires_grad=True)

    # Response model: p = σ((φ − b) / (s·u))
    probs = torch.sigmoid((phi - b.unsqueeze(-1).unsqueeze(-1)) /
                           (s.unsqueeze(-1).unsqueeze(-1) * u))
    masks = (torch.randn(B, A, H, W) > 0).float()
    mask_valid = torch.ones(B, A)

    nll = annotator_likelihood_loss(probs, masks, mask_valid)
    dice = soft_dice_loss(probs, masks, mask_valid)
    route = routing_balance_loss(routing)
    tv = total_variation_log_u(u)
    decorr = prototype_decorrelation_loss(prototypes)
    total = nll + dice + 0.1 * route + 0.01 * tv + 0.1 * decorr
    total.backward()
    assert phi.grad is not None and torch.isfinite(phi.grad).all()
    assert u_raw.grad is not None and torch.isfinite(u_raw.grad).all()
