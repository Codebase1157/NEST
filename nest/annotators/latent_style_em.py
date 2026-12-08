"""Latent-style EM for unknown annotator identities (Sec. IV-E / V-E).

Used on LIDC-IDRI and on the hidden-identity IMA++ ablation that matches
StyleSeg's setting [27]. The posterior responsibility of style m for the
j-th mask of image n is

    γ_nj(m) = ρ_m · ∏_i p(Y_nj(i) | φ_n(i), u_n(i), b_m, s_m)
              ─────────────────────────────────────────────────── ,
              Σ_{m'} ρ_{m'} · ∏_i p(...)

evaluated in log space with no gradient. Mask losses are then weighted by
the responsibilities and the mixing weights ρ follow their running average.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(slots=True, frozen=True)
class LatentStyleConfig:
    num_styles: int = 4                    # M
    running_momentum: float = 0.05
    log_responsibility_clip: float = -30.0


class LatentStyleEM(nn.Module):
    """Latent-style parameters (b_m, s_m, ρ_m) and the E-step."""

    def __init__(self, cfg: LatentStyleConfig) -> None:
        super().__init__()
        M = cfg.num_styles
        self.cfg = cfg
        self.b = nn.Parameter(torch.linspace(-1.0, 1.0, M))        # ordered init
        self.log_s = nn.Parameter(torch.zeros(M))
        self.register_buffer("log_rho", torch.full((M,), -float(torch.log(torch.tensor(M)))))

    # ------------------------------------------------------- E-step (no grad)
    @torch.no_grad()
    def e_step(self, phi: torch.Tensor, u: torch.Tensor,
               masks: torch.Tensor, mask_valid: torch.Tensor) -> torch.Tensor:
        """Return responsibilities ``γ`` of shape ``(B, J, M)``.

        Parameters
        ----------
        phi, u     : ``(B, 1, H, W)``
        masks      : ``(B, J, H, W)``   binary observed masks
        mask_valid : ``(B, J)``         1 for present masks, 0 for missing
        """
        B, J, H, W = masks.shape
        M = self.cfg.num_styles

        # Log-likelihood per style, evaluated in log space for numerical safety.
        b = self.b.view(1, 1, M, 1, 1)
        s = self.log_s.exp().clamp_min(0.25).view(1, 1, M, 1, 1)
        logits = (phi.unsqueeze(2) - b) / (s * u.unsqueeze(2) + 1e-6)   # (B,1,M,H,W)
        log_p1 = F.logsigmoid(logits)
        log_p0 = F.logsigmoid(-logits)
        y = masks.unsqueeze(2).to(logits.dtype)                        # (B,J,1,H,W)
        # Broadcast over styles.
        log_p_per_pixel = y * log_p1 + (1.0 - y) * log_p0              # (B,J,M,H,W)
        log_p = log_p_per_pixel.flatten(3).sum(dim=-1)                 # (B,J,M)
        log_p = log_p.clamp_min(self.cfg.log_responsibility_clip)

        log_rho = self.log_rho.view(1, 1, M)
        log_gamma = (log_p + log_rho) - torch.logsumexp(log_p + log_rho, dim=-1,
                                                        keepdim=True)
        gamma = log_gamma.exp()
        gamma = gamma * mask_valid.unsqueeze(-1)                        # zero out missing
        return gamma

    # --------------------------------------------- running mixture-weight update
    @torch.no_grad()
    def update_mixture_weights(self, gamma: torch.Tensor) -> None:
        batch_counts = gamma.flatten(0, 1).sum(dim=0) + 1e-6
        batch_log_rho = (batch_counts / batch_counts.sum()).log()
        mom = self.cfg.running_momentum
        self.log_rho.mul_(1.0 - mom).add_(batch_log_rho * mom)
