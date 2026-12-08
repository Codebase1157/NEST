"""Attribute evidence head.

Produces the shared evidence field φ as a per-pixel linear combination of K
attribute votes e_k(i), each the cosine-similarity contrast between a pair of
lesion/background prototypes. A pixel-wise softmax router weights the votes.

The routing is per-pixel (not per-image), which is what distinguishes NEST
from PAL's image-level top-K attribute selection.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttributeEvidenceHead(nn.Module):
    """Pixel-level attribute routing head.

    Parameters
    ----------
    embed_dim
        Decoder channel width ``C``.
    num_attribute_pairs
        Number of lesion/background prototype pairs ``K``.
    prototype_dim
        Width of the prototype vectors.
    temperature
        Softmax temperature ``τ`` used in the per-pixel router. Lower values
        make routing sharper.
    """

    def __init__(self, embed_dim: int = 128, num_attribute_pairs: int = 8,
                 prototype_dim: int = 64, temperature: float = 0.10) -> None:
        super().__init__()
        self.K = num_attribute_pairs
        self.D = prototype_dim
        self.temperature = float(temperature)

        self.project = nn.Conv2d(embed_dim, prototype_dim, kernel_size=1)
        # 2 K prototypes: k, +  for lesion; k, −  for background.
        self.prototypes_pos = nn.Parameter(torch.randn(num_attribute_pairs, prototype_dim) * 0.02)
        self.prototypes_neg = nn.Parameter(torch.randn(num_attribute_pairs, prototype_dim) * 0.02)
        self.router = nn.Conv2d(embed_dim, num_attribute_pairs, kernel_size=1)

    def forward(self, decoder_features: torch.Tensor,
                refined_queries: torch.Tensor | None = None,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(phi, routing, attribute_votes)``.

        - ``phi``           : evidence field, shape ``(B, 1, H, W)``.
        - ``routing``       : per-pixel softmax weights, shape ``(B, K, H, W)``.
                              Sums to one along the attribute axis.
        - ``attribute_votes``: per-attribute votes ``e_k(i)``, shape
                              ``(B, K, H, W)``.
        """
        B, _, H, W = decoder_features.shape

        features = self.project(decoder_features)                  # (B, D, H, W)
        features = F.normalize(features, dim=1, eps=1e-6)

        # Query-conditioning: inject the refined queries additively if given.
        if refined_queries is not None:
            # Average of refined queries → 1D vector per image added to features.
            cond = refined_queries.mean(dim=1).unsqueeze(-1).unsqueeze(-1)  # (B, Q, 1, 1)
            if cond.size(1) != features.size(1):
                cond = cond[:, : features.size(1)]
            features = features + cond[:, : features.size(1)]
            features = F.normalize(features, dim=1, eps=1e-6)

        pos = F.normalize(self.prototypes_pos, dim=-1, eps=1e-6)   # (K, D)
        neg = F.normalize(self.prototypes_neg, dim=-1, eps=1e-6)   # (K, D)

        # Per-pixel vote = cosine-similarity contrast. einsum keeps gradient clean.
        sim_pos = torch.einsum("bdhw,kd->bkhw", features, pos)
        sim_neg = torch.einsum("bdhw,kd->bkhw", features, neg)
        attribute_votes = sim_pos - sim_neg                        # (B, K, H, W)

        router_logits = self.router(decoder_features) / self.temperature
        routing = F.softmax(router_logits, dim=1)                  # (B, K, H, W)

        phi = (routing * attribute_votes).sum(dim=1, keepdim=True)  # (B, 1, H, W)

        return phi, routing, attribute_votes

    # -------------------------------------------------------------- diagnostics
    def prototype_cosine_similarity(self) -> torch.Tensor:
        """Pairwise cosine similarity between the K lesion prototypes.

        Used by the decorrelation loss to prevent prototype collapse.
        """
        p = F.normalize(self.prototypes_pos, dim=-1, eps=1e-6)
        return p @ p.transpose(0, 1)
