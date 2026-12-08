"""Spatial item-response model.

Given the shared evidence field φ, the ambiguity field u and annotator
parameters (b_a, s_a), this module produces per-annotator probability maps
and most-likely binary masks.

The observation model (Eq. (2) of the paper) is

    p_a(i) = σ( (φ(i) − b_a) / (s_a · u(i)) )

so predicted masks are nested across annotators: for b_1 < b_2 the mask of
annotator 1 contains the mask of annotator 2 at every pixel.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SpatialItemResponseModel(nn.Module):
    """Pixel-wise two-parameter logistic item-response model.

    Parameters
    ----------
    s_fixed
        If True, s_a is held at 1.0 for every annotator (NEST-1).
    s_min
        Lower bound on s_a to keep the map in Eq. (13) feasible.
    """

    def __init__(self, s_fixed: bool = False, s_min: float = 0.25) -> None:
        super().__init__()
        self.s_fixed = s_fixed
        self.s_min = float(s_min)

    def forward(
        self,
        phi: torch.Tensor,
        u: torch.Tensor,
        b: torch.Tensor,
        s: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-annotator probability map ``p_a``.

        Shapes
        ------
        phi, u : ``(B, 1, H, W)``
        b, s   : ``(B, A)``                where ``A`` is the number of annotators

        Returns
        -------
        p : ``(B, A, H, W)`` with values in (0, 1)
        """
        if self.s_fixed:
            s = torch.ones_like(s)
        s = s.clamp_min(self.s_min)
        # Broadcast φ, u to (B, 1, H, W) and b, s to (B, A, 1, 1).
        b_ = b.unsqueeze(-1).unsqueeze(-1)
        s_ = s.unsqueeze(-1).unsqueeze(-1)
        logits = (phi - b_) / (s_ * u + 1e-6)
        return torch.sigmoid(logits)

    # --------------------------------------------------------- derived outputs
    @staticmethod
    def most_likely_mask(phi: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Threshold φ at each annotator's cut level b_a.

        Returns binary masks ``(B, A, H, W)``. By construction these are nested
        across annotators (Proposition 1).
        """
        b_ = b.unsqueeze(-1).unsqueeze(-1)
        return (phi > b_).to(phi.dtype)

    @staticmethod
    def consensus_mask(phi: torch.Tensor, b0: float = 0.0) -> torch.Tensor:
        """The median annotator's most likely mask is ``{φ > b_0}``."""
        return (phi > b0).to(phi.dtype)

    @staticmethod
    def style_and_ambiguity(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact disagreement decomposition (Proposition 2).

        Given per-annotator probabilities ``(B, A, H, W)``, return

        - S(i) = Var_a p_a(i)                          (style term)
        - A(i) = mean_a p_a(i) · (1 − p_a(i))          (ambiguity term)

        and the identity ``bar{p}(1 − bar{p}) = S + A`` holds exactly.
        """
        mean_p = p.mean(dim=1, keepdim=True)
        S = ((p - mean_p) ** 2).mean(dim=1, keepdim=True)
        A = (p * (1.0 - p)).mean(dim=1, keepdim=True)
        return S, A
