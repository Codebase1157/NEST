"""Hierarchical prior on annotator parameters (Eq. (7) of the paper)."""

from __future__ import annotations

import math

import torch


def hierarchical_prior_logpdf(b: torch.Tensor, log_s: torch.Tensor,
                              sigma_b: float = 2.0, sigma_log_s: float = 0.45,
                              ) -> torch.Tensor:
    """Return the log-prior of all annotator parameters, summed.

    Model
    -----
    b_a      ~ N(0, σ_b²)
    log s_a  ~ N(0, σ_log_s²)
    """
    const = -0.5 * math.log(2 * math.pi)
    log_b = const - math.log(sigma_b) - 0.5 * (b / sigma_b) ** 2
    log_s_ = const - math.log(sigma_log_s) - 0.5 * (log_s / sigma_log_s) ** 2
    return log_b.sum() + log_s_.sum()
