"""Loss subpackage."""
from __future__ import annotations

from .annotator_likelihood import annotator_likelihood_loss
from .boundary_weighting import boundary_distance_weights
from .dice import soft_dice_loss
from .attribute_decorrelation import prototype_decorrelation_loss
from .routing_regularisation import routing_balance_loss
from .ambiguity_tv import total_variation_log_u
from .linear_head import linear_head_loss
from .total import total_objective, LossBundle

__all__ = [
    "annotator_likelihood_loss",
    "boundary_distance_weights",
    "soft_dice_loss",
    "prototype_decorrelation_loss",
    "routing_balance_loss",
    "total_variation_log_u",
    "linear_head_loss",
    "total_objective",
    "LossBundle",
]
