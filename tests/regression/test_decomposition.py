"""Regression test for Proposition 2 — pbar·(1−pbar) = S + A exactly."""

from __future__ import annotations

import pytest
import torch

from nest.theory.decomposition import check_decomposition_proposition_2


pytestmark = pytest.mark.regression


def test_decomposition_identity_on_random_probabilities() -> None:
    torch.manual_seed(0)
    probs = torch.sigmoid(torch.randn(4, 5, 32, 32))      # (B, A, H, W)
    residual = check_decomposition_proposition_2(probs, tolerance=1e-6)
    assert residual < 1e-6


def test_decomposition_identity_on_extreme_probabilities() -> None:
    probs = torch.full((1, 3, 16, 16), 0.9999)
    residual = check_decomposition_proposition_2(probs, tolerance=1e-6)
    assert residual < 1e-6
