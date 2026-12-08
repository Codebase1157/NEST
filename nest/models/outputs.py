"""Typed container for NEST forward-pass outputs.

Prefer this over an unlabelled tuple so downstream tools (metrics, exports,
visualisation) do not silently depend on positional order.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(slots=True)
class NestOutput:
    """Structured output of the NEST forward pass.

    Attributes
    ----------
    phi
        Shared evidence field ``(B, 1, H, W)``.
    u
        Ambiguity field ``(B, 1, H, W)``.
    coarse_mask_logits
        Coarse linear head logits used to guide soft-masked attention.
    routing
        Per-pixel attribute routing weights ``(B, K, H, W)``; sums to 1.
    attribute_votes
        Per-attribute votes ``e_k(i)`` ``(B, K, H, W)``.
    probability_maps
        Per-annotator probabilities ``p_a(i)`` ``(B, A, H, W)`` (when
        annotator parameters are provided).
    consensus_mask
        Most-likely mask of the median annotator ``{φ > 0}``.
    annotator_masks
        Per-annotator most-likely masks ``{φ > b_a}`` ``(B, A, H, W)``.
    style_map_S
        Pixel-wise style term from Prop. 2.
    ambiguity_map_A
        Pixel-wise ambiguity term from Prop. 2.
    """

    phi: torch.Tensor
    u: torch.Tensor
    coarse_mask_logits: torch.Tensor
    routing: torch.Tensor
    attribute_votes: torch.Tensor
    probability_maps: torch.Tensor | None = None
    consensus_mask: torch.Tensor | None = None
    annotator_masks: torch.Tensor | None = None
    style_map_S: torch.Tensor | None = None
    ambiguity_map_A: torch.Tensor | None = None

    # ------------------------------------------------------------- utilities
    def detach(self) -> "NestOutput":
        """Return a copy with every tensor detached from the graph."""
        return NestOutput(**{
            k: (v.detach() if isinstance(v, torch.Tensor) else v)
            for k, v in self._to_dict().items()
        })

    def to(self, device: str | torch.device) -> "NestOutput":
        """Move every tensor to the given device."""
        return NestOutput(**{
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in self._to_dict().items()
        })

    def _to_dict(self) -> dict[str, torch.Tensor | None]:
        return {name: getattr(self, name) for name in self.__slots__}
