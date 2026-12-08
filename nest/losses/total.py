"""Full objective assembly (Eq. (9))."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..annotators.hierarchical_prior import hierarchical_prior_logpdf
from .ambiguity_tv import total_variation_log_u
from .annotator_likelihood import annotator_likelihood_loss
from .attribute_decorrelation import prototype_decorrelation_loss
from .boundary_weighting import boundary_distance_weights
from .dice import soft_dice_loss
from .linear_head import linear_head_loss
from .routing_regularisation import routing_balance_loss


@dataclass(slots=True)
class LossBundle:
    """Decomposed loss components, logged per step for auditability."""
    total: torch.Tensor
    nll: torch.Tensor
    dice: torch.Tensor
    decorr: torch.Tensor
    route: torch.Tensor
    tv_u: torch.Tensor
    linear: torch.Tensor
    prior: torch.Tensor
    extras: dict[str, torch.Tensor] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().item()),
            "nll": float(self.nll.detach().item()),
            "dice": float(self.dice.detach().item()),
            "decorr": float(self.decorr.detach().item()),
            "route": float(self.route.detach().item()),
            "tv_u": float(self.tv_u.detach().item()),
            "linear": float(self.linear.detach().item()),
            "prior": float(self.prior.detach().item()),
            **{k: float(v.detach().item()) for k, v in self.extras.items()},
        }


def total_objective(
    probability_maps: torch.Tensor,
    coarse_logits: torch.Tensor,
    routing: torch.Tensor,
    u: torch.Tensor,
    masks: torch.Tensor,
    mask_valid: torch.Tensor,
    attribute_prototypes: torch.Tensor,
    b: torch.Tensor,
    log_s: torch.Tensor,
    *,
    lambda_D: float = 1.0,
    lambda_c: float = 0.10,
    lambda_r: float = 0.08,
    lambda_l: float = 0.12,
    gamma: float = 0.012,
    sigma_b: float = 2.0,
    sigma_log_s: float = 0.45,
    alpha_border: float = 3.0,
    tau_b: float = 10.0,
) -> LossBundle:
    omega = boundary_distance_weights(masks, mask_valid, alpha=alpha_border, tau_b=tau_b)
    nll = annotator_likelihood_loss(probability_maps, masks, mask_valid, omega)
    dice = soft_dice_loss(probability_maps, masks, mask_valid)
    decorr = prototype_decorrelation_loss(attribute_prototypes)
    route = routing_balance_loss(routing)
    tv_u = total_variation_log_u(u)
    linear = linear_head_loss(coarse_logits, masks, mask_valid)
    log_prior = hierarchical_prior_logpdf(b, log_s, sigma_b=sigma_b, sigma_log_s=sigma_log_s)
    prior = -log_prior

    total = (
        nll
        + lambda_D * dice
        + lambda_c * decorr
        + lambda_r * route
        + gamma * tv_u
        + lambda_l * linear
        + prior
    )
    return LossBundle(total=total, nll=nll, dice=dice, decorr=decorr,
                       route=route, tv_u=tv_u, linear=linear, prior=prior)
