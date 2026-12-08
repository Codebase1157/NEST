"""PVTv2 encoder wrapper.

Wraps the `timm` PVTv2 implementation, exposes four-scale feature maps and
makes pretrained-weight loading explicit, including a SHA-256 integrity check
against the expected checksum recorded in the model config.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class BackboneSpec:
    name: str = "pvt_v2_b2"
    pretrained: str | bool = "imagenet"
    pretrained_weights_sha256: str | None = None
    features_only: bool = True
    out_indices: tuple[int, ...] = (0, 1, 2, 3)


class PVTv2Backbone(nn.Module):
    """PVTv2 encoder with four-scale feature output.

    Parameters
    ----------
    spec : BackboneSpec
        Configuration object parsed from `configs/model/*.yaml`.
    weights_path : Path or str or None
        Optional override for a locally cached weights file. When provided, the
        file's SHA-256 is verified against ``spec.pretrained_weights_sha256``.
    """

    def __init__(self, spec: BackboneSpec, weights_path: str | Path | None = None) -> None:
        super().__init__()
        self.spec = spec
        try:
            import timm  # local import so users without timm can import the package
        except ImportError as exc:
            raise ImportError(
                "timm is required for the PVTv2 backbone. "
                "Install it via `pip install -r requirements/base.txt`."
            ) from exc

        self.body = timm.create_model(
            spec.name,
            pretrained=(spec.pretrained is True or spec.pretrained == "imagenet")
                       and weights_path is None,
            features_only=spec.features_only,
            out_indices=spec.out_indices,
        )
        if weights_path is not None:
            self._load_local_weights(Path(weights_path))

        self.feature_info = self.body.feature_info
        self.channels: tuple[int, ...] = tuple(info["num_chs"] for info in self.feature_info)

    # ------------------------------------------------------------------ utils
    def _load_local_weights(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Backbone weights not found at {path!s}")
        expected = self.spec.pretrained_weights_sha256
        if expected:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected:
                raise RuntimeError(
                    f"Backbone weights SHA-256 mismatch: expected {expected}, got {digest}."
                )
        state = torch.load(path, map_location="cpu")
        if "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = self.body.load_state_dict(state, strict=False)
        logger.info(
            "Loaded PVTv2 weights from %s (missing=%d, unexpected=%d).",
            path, len(missing), len(unexpected),
        )

    # ---------------------------------------------------------------- forward
    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Return a list of four-scale feature maps ``[F1, F2, F3, F4]``."""
        return list(self.body(images))
