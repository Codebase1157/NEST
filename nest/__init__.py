"""NEST: Nested Evidence–Threshold Learning.

Multi-annotator segmentation framework in which every annotator's mask is a
level set of a single shared lesion-evidence field φ, cut at that annotator's
personal threshold b_a, with a pixel-wise ambiguity field u that controls the
sharpness of the transition.

Subpackages
-----------
models          — PVTv2 backbone, pixel decoder, three heads, response model
data            — dataset readers, transforms, manifests, frozen splits
losses          — likelihood, boundary weighting, Dice, routing, TV, prior
annotators      — parameter store, hierarchical prior, latent-style EM,
                  few-shot personalisation to an unseen annotator
inference       — predict, explain (S / A / attribute attribution), export
metrics         — segmentation, multi-annotator, calibration, statistics
theory          — nestedness, decomposition and identifiability (Props. 1–3)
utils           — seed, checkpoint, logging, device
visualization   — mask overlays, uncertainty maps, attribute attribution,
                  paper-figure reproduction
"""

from __future__ import annotations

__version__ = "0.1.0rc1"
__author__ = "The NEST Authors"
__all__ = [
    "__version__",
    "__author__",
    "models",
    "data",
    "losses",
    "annotators",
    "inference",
    "metrics",
    "theory",
    "utils",
    "visualization",
]
