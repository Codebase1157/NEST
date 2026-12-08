"""Per-attribute attribution overlays (Section VIII)."""

from __future__ import annotations

import numpy as np


def render_attribute_attribution(
    routing: np.ndarray,                # (K, H, W) softmax routing
    attribute_votes: np.ndarray,        # (K, H, W) e_k(i)
    top_k: int = 3,
    cmap: str = "viridis",
) -> dict[str, np.ndarray]:
    """Return per-attribute contribution maps for the top-K attributes."""
    try:
        from matplotlib import cm
    except ImportError as exc:                                     # pragma: no cover
        raise ImportError("Attribution rendering requires matplotlib.") from exc

    contrib = routing * attribute_votes               # (K, H, W)
    K = contrib.shape[0]
    top = np.argsort(-contrib.sum(axis=(-1, -2)))[:top_k]
    cmap_obj = cm.get_cmap(cmap)
    out: dict[str, np.ndarray] = {}
    vmax = float(contrib.max()) or 1.0
    for rank, k in enumerate(top):
        normed = np.clip(contrib[k] / vmax, 0.0, 1.0)
        rgba = cmap_obj(normed)
        out[f"attr_top{rank + 1}_k{k}"] = (rgba[..., :3] * 255).astype(np.uint8)
    out["__order__"] = np.asarray(top, dtype=np.int64)
    _ = K
    return out
