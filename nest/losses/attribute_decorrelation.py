"""Attribute prototype decorrelation (PAL's L_decorr)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def prototype_decorrelation_loss(prototypes: torch.Tensor) -> torch.Tensor:
    """Pushes the K prototypes away from pairwise alignment.

    Returns the mean squared off-diagonal entry of the K×K Gram matrix of
    L2-normalised prototypes.
    """
    p = F.normalize(prototypes, dim=-1, eps=1e-6)              # (K, D)
    gram = p @ p.transpose(0, 1)                               # (K, K)
    K = gram.size(0)
    off_diag = gram - torch.eye(K, device=gram.device, dtype=gram.dtype)
    return (off_diag ** 2).sum() / max(K * (K - 1), 1)
