"""Explanation outputs — S, A and per-attribute attribution."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..models.outputs import NestOutput
from ..models.response_model import SpatialItemResponseModel


@dataclass(slots=True)
class Explanation:
    style_map_S: torch.Tensor           # (B, 1, H, W)
    ambiguity_map_A: torch.Tensor       # (B, 1, H, W)
    share_of_ambiguity: torch.Tensor    # A / (A + S), (B, 1, H, W)
    attribute_contributions: torch.Tensor  # (B, K, H, W)
    top_k_per_pixel: torch.Tensor       # (B, k, H, W) attribute indices


def explain_prediction(out: NestOutput, k_top: int = 3) -> Explanation:
    """Return the Explanation triple used for Section VIII qualitative figures."""
    if out.probability_maps is None:
        raise ValueError("explain_prediction requires per-annotator probability maps.")
    S, A = SpatialItemResponseModel.style_and_ambiguity(out.probability_maps)
    share = A / (A + S + 1e-6)

    # Pixel-level attribute contribution to φ = routing · attribute_votes.
    contributions = out.routing * out.attribute_votes               # (B, K, H, W)
    _, top_idx = contributions.topk(k=k_top, dim=1)                 # (B, k, H, W)
    return Explanation(
        style_map_S=S,
        ambiguity_map_A=A,
        share_of_ambiguity=share,
        attribute_contributions=contributions,
        top_k_per_pixel=top_idx,
    )
