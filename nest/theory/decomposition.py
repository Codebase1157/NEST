"""Proposition 2 — exact S + A decomposition of the disagreement."""

from __future__ import annotations

import torch


def check_decomposition_proposition_2(probability_maps: torch.Tensor,
                                       tolerance: float = 1e-6) -> float:
    """Return the largest pixel-wise residual ``|bar{p}(1 − bar{p}) − (S + A)|``.

    For the model to satisfy Proposition 2 exactly, this residual must be at
    machine precision. A single scalar is returned so tests can assert
    ``residual < tolerance``.
    """
    mean_p = probability_maps.mean(dim=1, keepdim=True)
    S = ((probability_maps - mean_p) ** 2).mean(dim=1, keepdim=True)
    A = (probability_maps * (1.0 - probability_maps)).mean(dim=1, keepdim=True)
    lhs = mean_p * (1.0 - mean_p)
    residual = (lhs - (S + A)).abs().max().item()
    if residual > tolerance:
        raise AssertionError(
            f"Decomposition identity violated: max residual {residual:.3e} > {tolerance:.3e}",
        )
    return float(residual)
