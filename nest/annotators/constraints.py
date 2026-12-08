"""Identifiability anchors (Sec. IV-D).

Three exact symmetries of the likelihood are removed by construction:

1. Adding a constant to φ and every b_a.           → ``median(b) = 0``.
2. Multiplying φ, b_a and s_a·u by a common scalar.→ ``mean(log s) = 0``.
3. Moving a factor from u into every s_a.          → see ``AmbiguityHead``,
                                                      which centres log u.

After these anchors, the consensus mask ``{φ > 0}`` is, by definition, the
median annotator's most likely mask.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def apply_identifiability_anchors(b: torch.Tensor, log_s: torch.Tensor,
                                  s_fixed: bool = False,
                                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return anchored copies of ``(b, log_s)``.

    The anchors are applied *without* a gradient so the optimiser sees the
    unanchored parameters; this matches the paper's convention and makes
    checkpoint restoration stable.
    """
    b_anchored = b - b.median()
    if s_fixed:
        log_s_anchored = torch.zeros_like(log_s)
    else:
        log_s_anchored = log_s - log_s.mean()
    return b_anchored, log_s_anchored
