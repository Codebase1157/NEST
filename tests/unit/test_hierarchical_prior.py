"""Unit tests for the annotator hierarchical prior."""

from __future__ import annotations

import math

import torch

from nest.annotators.hierarchical_prior import hierarchical_prior_logpdf


def test_zero_parameters_at_mode_give_known_logpdf() -> None:
    b = torch.zeros(3)
    log_s = torch.zeros(3)
    sigma_b = 2.0
    sigma_log_s = 0.45
    val = hierarchical_prior_logpdf(b, log_s, sigma_b, sigma_log_s).item()
    expected = 3 * (-0.5 * math.log(2 * math.pi) - math.log(sigma_b)) + \
               3 * (-0.5 * math.log(2 * math.pi) - math.log(sigma_log_s))
    assert abs(val - expected) < 1e-5


def test_prior_shrinks_extreme_values() -> None:
    small = hierarchical_prior_logpdf(torch.tensor([0.1]), torch.tensor([0.0]))
    large = hierarchical_prior_logpdf(torch.tensor([5.0]), torch.tensor([0.0]))
    assert small.item() > large.item()
