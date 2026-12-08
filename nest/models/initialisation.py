"""Consistent initialisation of model, prototype and annotator parameters."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .nest import NEST


def initialise_nest(model: NEST, prototype_std: float = 0.02) -> NEST:
    """Reinitialise attribute prototypes and annotator-free heads.

    The backbone's pretrained weights are untouched. The coarse head, pattern
    queries and attribute router are reinitialised with small Gaussian noise
    so their outputs start near zero; this gives the hierarchical prior a
    neutral starting point for annotator parameters.
    """
    nn.init.normal_(model.evidence.prototypes_pos, mean=0.0, std=prototype_std)
    nn.init.normal_(model.evidence.prototypes_neg, mean=0.0, std=prototype_std)
    nn.init.normal_(model.pattern.queries, mean=0.0, std=prototype_std)

    for m in model.coarse_head.block:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    for m in model.ambiguity.block:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    return model


def initial_annotator_parameters(num_annotators: int,
                                 sigma_b: float = 2.0,
                                 sigma_log_s: float = 0.45) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw initial (b, log s) pairs from the hierarchical prior.

    The returned ``log_s`` is then exponentiated and centred so that
    ``mean(log s) = 0`` — see ``nest.annotators.constraints``.
    """
    b = torch.randn(num_annotators) * sigma_b
    log_s = torch.randn(num_annotators) * sigma_log_s
    log_s = log_s - log_s.mean()
    return b - b.median(), log_s
