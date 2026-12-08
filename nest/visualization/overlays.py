"""Draw mask contours over the RGB image."""

from __future__ import annotations

import numpy as np

_COLOURS = {
    "consensus": (0, 180, 0),
    "nest":      (0, 100, 255),
    "real":      (255, 110, 0),
    "baseline":  (200, 0, 200),
}


def draw_mask_overlays(image: np.ndarray, masks: dict[str, np.ndarray],
                        alpha: float = 0.6, thickness: int = 2) -> np.ndarray:
    """Return the image with named mask contours drawn on top."""
    try:
        import cv2
    except ImportError as exc:                                     # pragma: no cover
        raise ImportError("Overlays require opencv-python-headless.") from exc

    canvas = image.copy()
    for name, mask in masks.items():
        colour = _COLOURS.get(name, (255, 255, 255))
        bin_mask = (mask > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, colour, thickness)
    if alpha < 1.0:
        canvas = (alpha * canvas + (1.0 - alpha) * image).astype(np.uint8)
    return canvas
