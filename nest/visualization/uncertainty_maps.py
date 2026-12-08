"""Render S and A on a perceptually uniform, colourblind-friendly scale."""

from __future__ import annotations

import numpy as np


def render_style_and_ambiguity(
    style_map_S: np.ndarray,
    ambiguity_map_A: np.ndarray,
    cmap: str = "viridis",
    vmax: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (S_png, A_png) uint8 RGB images on a shared colourmap.

    The map is viridis by default — perceptually uniform, colourblind-safe,
    and shared between S and A so intensities are directly comparable.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib import cm
    except ImportError as exc:                                     # pragma: no cover
        raise ImportError("Rendering requires matplotlib.") from exc
    _ = plt                                                        # keep import side-effects

    vmax = vmax if vmax is not None else max(style_map_S.max(), ambiguity_map_A.max())
    vmax = float(vmax) if vmax > 0 else 1.0
    cmap_obj = cm.get_cmap(cmap)
    S_rgba = cmap_obj(np.clip(style_map_S / vmax, 0.0, 1.0))
    A_rgba = cmap_obj(np.clip(ambiguity_map_A / vmax, 0.0, 1.0))
    return (S_rgba[..., :3] * 255).astype(np.uint8), (A_rgba[..., :3] * 255).astype(np.uint8)
