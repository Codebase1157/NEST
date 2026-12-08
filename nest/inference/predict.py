"""Inference API for a trained NEST network."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from ..models.nest import NEST
from ..models.outputs import NestOutput
from ..utils.checkpoint import load_checkpoint


@dataclass(slots=True)
class PredictionBundle:
    phi: torch.Tensor
    u: torch.Tensor
    consensus_mask: torch.Tensor
    probability_map: torch.Tensor | None
    annotator_mask: torch.Tensor | None
    style_map_S: torch.Tensor | None
    ambiguity_map_A: torch.Tensor | None
    attribute_shares: torch.Tensor
    image_id: str | None = None


class NestPredictor:
    """Thin wrapper around a trained ``NEST`` for single-image or batch prediction."""

    def __init__(self, model: NEST, device: str | torch.device = "cuda",
                 annotator_params: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        if annotator_params is not None:
            self._b, self._log_s = annotator_params
        else:
            self._b, self._log_s = None, None

    # ---------------------------------------------------------------- loaders
    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cuda",
                        ) -> "NestPredictor":
        state = load_checkpoint(Path(path), map_location=device)
        model = NEST(state.model_config)
        model.load_state_dict(state.model_state_dict, strict=False)
        annot = (state.annotator_parameters["b"], state.annotator_parameters["log_s"])
        return cls(model=model, device=device, annotator_params=annot)

    # ---------------------------------------------------------------- queries
    @torch.no_grad()
    def predict(self, image: torch.Tensor,
                annotator_index: int | None = None) -> PredictionBundle:
        """Run one forward pass over a single image or a batch."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(self.device)

        if annotator_index is not None and self._b is not None:
            b = self._b[annotator_index].view(1, 1).to(self.device)
            s = self._log_s[annotator_index].exp().view(1, 1).to(self.device)
        else:
            b = s = None
        out = self.model(image, b=b, s=s)
        return _bundle(out)

    @torch.no_grad()
    def predict_for_annotator(self, image: torch.Tensor,
                              b: float, s: float) -> PredictionBundle:
        """Return the prediction for a specific (b, s) pair, e.g. a new annotator."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(self.device)
        b_t = torch.tensor([[b]], device=self.device)
        s_t = torch.tensor([[s]], device=self.device)
        out = self.model(image, b=b_t, s=s_t)
        return _bundle(out)


def _bundle(out: NestOutput) -> PredictionBundle:
    return PredictionBundle(
        phi=out.phi,
        u=out.u,
        consensus_mask=out.consensus_mask,
        probability_map=out.probability_maps,
        annotator_mask=out.annotator_masks,
        style_map_S=out.style_map_S,
        ambiguity_map_A=out.ambiguity_map_A,
        attribute_shares=out.routing,
    )
