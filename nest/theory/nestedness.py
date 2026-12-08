"""Proposition 1 — predicted masks are nested when cut levels are ordered."""

from __future__ import annotations

import torch


def check_nestedness_proposition_1(phi: torch.Tensor, cut_levels: torch.Tensor,
                                   tolerance: int = 0) -> bool:
    """Verify numerically that ordered cut levels produce nested masks.

    Parameters
    ----------
    phi         : ``(B, 1, H, W)``
    cut_levels  : ``(A,)`` — any numeric order
    tolerance   : allowed number of violating pixels per ordered pair; ``0``
                  for the strict check.

    Returns
    -------
    True if every ordered pair ``(b_i < b_j)`` gives ``{φ > b_j} ⊆ {φ > b_i}``.
    """
    order = torch.argsort(cut_levels)                              # ascending
    cuts = cut_levels[order]
    masks = [phi > b for b in cuts]
    # Enforce nested containment.
    for i in range(len(masks) - 1):
        smaller = masks[i + 1]
        larger = masks[i]
        violations = (smaller & ~larger).sum().item()
        if violations > tolerance:
            return False
    return True
