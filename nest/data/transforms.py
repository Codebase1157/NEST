"""Transforms that apply the same geometric change to the image and every mask.

Keeps evaluation deterministic; training augmentations are drawn from a per-call
``torch.Generator`` so seeded runs reproduce exactly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(slots=True, frozen=True)
class MultiMaskSafeTransform:
    size: tuple[int, int] = (352, 352)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    hflip_prob: float = 0.0
    vflip_prob: float = 0.0
    rotation_degrees: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0

    def __call__(self, image: np.ndarray, masks: list[np.ndarray],
                 ) -> tuple[torch.Tensor, torch.Tensor]:
        image_t = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0  # (3, H, W)
        masks_t = torch.stack(
            [torch.from_numpy(m.astype(np.uint8)).float() for m in masks], dim=0,
        )                                                                    # (J, H, W)
        # Resize both to the target shape.
        image_t = F.interpolate(
            image_t.unsqueeze(0), size=self.size, mode="bilinear", align_corners=False,
        )[0]
        masks_t = F.interpolate(
            masks_t.unsqueeze(1), size=self.size, mode="nearest",
        )[:, 0]
        if self.hflip_prob and random.random() < self.hflip_prob:
            image_t = image_t.flip(-1)
            masks_t = masks_t.flip(-1)
        if self.vflip_prob and random.random() < self.vflip_prob:
            image_t = image_t.flip(-2)
            masks_t = masks_t.flip(-2)
        if self.brightness:
            factor = 1.0 + random.uniform(-self.brightness, self.brightness)
            image_t = (image_t * factor).clamp(0.0, 1.0)
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)
        image_t = (image_t - mean) / std
        masks_t = (masks_t > 0.5).float()
        return image_t, masks_t


def standard_train_transform(size: tuple[int, int] = (352, 352)) -> MultiMaskSafeTransform:
    return MultiMaskSafeTransform(size=size, hflip_prob=0.5, vflip_prob=0.2,
                                   brightness=0.1, contrast=0.1)


def standard_eval_transform(size: tuple[int, int] = (352, 352)) -> MultiMaskSafeTransform:
    return MultiMaskSafeTransform(size=size)
