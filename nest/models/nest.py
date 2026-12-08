"""End-to-end NEST network.

Composes backbone + decoder + three heads + response model, and returns a
single ``NestOutput`` dataclass. The network itself holds no annotator
parameters; the annotator parameter store lives in ``nest.annotators``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ambiguity_head import AmbiguityHead
from .attribute_evidence import AttributeEvidenceHead
from .backbone import BackboneSpec, PVTv2Backbone
from .decoder import LightweightPixelDecoder
from .linear_head import LinearCoarseHead
from .outputs import NestOutput
from .pattern_mining import PatternMiningModule
from .response_model import SpatialItemResponseModel


@dataclass(slots=True, frozen=True)
class NestConfig:
    backbone: BackboneSpec
    embed_dim: int = 128
    num_attribute_pairs: int = 8
    prototype_dim: int = 64
    temperature: float = 0.10
    pattern_queries: int = 16
    pattern_scales: tuple[int, ...] = (8, 16, 32)
    ambiguity_floor: float = 0.05
    s_fixed: bool = False               # True = NEST-1
    s_min: float = 0.25


class NEST(nn.Module):
    """NEST network (NEST-1 when ``cfg.s_fixed`` else NEST-2)."""

    def __init__(self, cfg: NestConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = PVTv2Backbone(cfg.backbone)
        self.decoder = LightweightPixelDecoder(
            in_channels=self.backbone.channels, embed_dim=cfg.embed_dim,
        )
        self.coarse_head = LinearCoarseHead(cfg.embed_dim)
        self.pattern = PatternMiningModule(
            embed_dim=cfg.embed_dim,
            num_queries=cfg.pattern_queries,
            scales=cfg.pattern_scales,
        )
        self.evidence = AttributeEvidenceHead(
            embed_dim=cfg.embed_dim,
            num_attribute_pairs=cfg.num_attribute_pairs,
            prototype_dim=cfg.prototype_dim,
            temperature=cfg.temperature,
        )
        self.ambiguity = AmbiguityHead(
            in_channels=cfg.embed_dim,
            output_floor=cfg.ambiguity_floor,
        )
        self.response = SpatialItemResponseModel(
            s_fixed=cfg.s_fixed, s_min=cfg.s_min,
        )

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        images: torch.Tensor,
        b: torch.Tensor | None = None,
        s: torch.Tensor | None = None,
        image_hw: tuple[int, int] | None = None,
    ) -> NestOutput:
        """Run one forward pass.

        Parameters
        ----------
        images : (B, 3, H, W)
        b, s   : (B, A) annotator parameters. When None, the output omits
                 per-annotator fields and still carries φ, u and the consensus
                 mask ``{φ > 0}``.
        image_hw : output resolution. Defaults to the input resolution.
        """
        target_hw = image_hw if image_hw is not None else images.shape[-2:]
        features = self.backbone(images)
        fused = self.decoder(features)                                 # (B, C, h, w)
        coarse = self.coarse_head(fused)                               # (B, 1, h, w)
        queries = self.pattern(fused, coarse)                          # (B, Q, C)
        phi, routing, votes = self.evidence(fused, queries)            # (B, 1/K, h, w)
        u = self.ambiguity(fused)                                      # (B, 1, h, w)

        # Upsample φ and u to the requested output resolution (typically the
        # input resolution) so downstream consumers do not have to.
        phi_up = _upsample(phi, target_hw)
        u_up = _upsample(u, target_hw)
        coarse_up = _upsample(coarse, target_hw)
        routing_up = _upsample(routing, target_hw)
        votes_up = _upsample(votes, target_hw)

        out = NestOutput(
            phi=phi_up, u=u_up,
            coarse_mask_logits=coarse_up,
            routing=routing_up,
            attribute_votes=votes_up,
        )
        out.consensus_mask = self.response.consensus_mask(phi_up, b0=0.0)

        if b is not None and s is not None:
            probs = self.response(phi_up, u_up, b, s)
            out.probability_maps = probs
            out.annotator_masks = self.response.most_likely_mask(phi_up, b)
            S, A = self.response.style_and_ambiguity(probs)
            out.style_map_S = S
            out.ambiguity_map_A = A

        return out


def _upsample(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    if x.shape[-2:] == tuple(hw):
        return x
    return F.interpolate(x, size=hw, mode="bilinear", align_corners=False)
