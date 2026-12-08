"""Synthetic scenes for the theory tests.

Produces an evidence field with a known signed-distance interpretation and a
known ambiguity field (high on randomly chosen arcs of the border), then
samples annotator masks from Eq. (1) with user-provided (b_a, s_a). The
S and A maps predicted from this synthetic data are then compared with the
known truth — the setting used for the AUROC numbers in Section VII-E.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(slots=True, frozen=True)
class SyntheticScene:
    phi: torch.Tensor                   # (1, 1, H, W)
    u: torch.Tensor                     # (1, 1, H, W)
    masks: torch.Tensor                 # (1, A, H, W) binary samples
    b: torch.Tensor                     # (A,)
    s: torch.Tensor                     # (A,)
    style_truth: torch.Tensor           # (1, 1, H, W) binary "style-dominated" label
    ambiguity_truth: torch.Tensor       # (1, 1, H, W) binary "ambiguity-dominated" label


def generate_synthetic_scene(
    size: tuple[int, int] = (128, 128),
    num_annotators: int = 5,
    sharp_u: float = 0.12,
    diffuse_u: float = 0.55,
    seed: int = 20260101,
) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    H, W = size
    yy, xx = np.mgrid[:H, :W]
    cy, cx = H / 2.0, W / 2.0
    radius = min(H, W) / 3.0
    phi = (radius - np.hypot(yy - cy, xx - cx)).astype(np.float32)   # SDF > 0 inside

    # High-ambiguity arc: right-hand half of the border.
    ambiguous_arc = np.abs(phi) < 8.0
    ambiguous_arc &= xx > cx
    u = np.where(ambiguous_arc, diffuse_u, sharp_u).astype(np.float32)

    b = rng.normal(loc=0.0, scale=1.5, size=num_annotators).astype(np.float32)
    b.sort()
    s = np.exp(rng.normal(loc=0.0, scale=0.3, size=num_annotators)).astype(np.float32)

    # Sample masks from the IRT model.
    masks = np.empty((num_annotators, H, W), dtype=np.uint8)
    for a in range(num_annotators):
        logits = (phi - b[a]) / (s[a] * u + 1e-6)
        prob = 1.0 / (1.0 + np.exp(-logits))
        masks[a] = rng.binomial(1, prob).astype(np.uint8)

    # Style-dominated ≈ sharp border band; ambiguity-dominated ≈ diffuse band.
    sharp_band = (np.abs(phi) < 8.0) & ~ambiguous_arc
    diffuse_band = ambiguous_arc

    return SyntheticScene(
        phi=torch.from_numpy(phi).unsqueeze(0).unsqueeze(0),
        u=torch.from_numpy(u).unsqueeze(0).unsqueeze(0),
        masks=torch.from_numpy(masks).unsqueeze(0).float(),
        b=torch.from_numpy(b),
        s=torch.from_numpy(s),
        style_truth=torch.from_numpy(sharp_band.astype(np.float32)).unsqueeze(0).unsqueeze(0),
        ambiguity_truth=torch.from_numpy(diffuse_band.astype(np.float32)).unsqueeze(0).unsqueeze(0),
    )
