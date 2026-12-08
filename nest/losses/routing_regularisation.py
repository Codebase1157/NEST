"""Batch-level routing balance (Eq. (10) of the paper).

L_route = K · Σ_k bar{π}_k² where bar{π}_k is the batch-mean routing weight
for attribute k. Minimised at K when the K attributes are used equally on
average; it does **not** prevent an individual pixel from relying on a
single attribute (which is the behaviour we want).
"""

from __future__ import annotations

import torch


def routing_balance_loss(routing: torch.Tensor) -> torch.Tensor:
    """
    Parameters
    ----------
    routing : ``(B, K, H, W)`` softmax router outputs (sum to 1 over K).
    """
    bar_pi = routing.mean(dim=(0, -1, -2))                     # (K,)
    K = bar_pi.size(0)
    return K * (bar_pi ** 2).sum()
