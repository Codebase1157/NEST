"""Device selection with mixed-precision helper."""

from __future__ import annotations

import torch


def pick_device(prefer: str = "cuda") -> torch.device:
    """Return a usable ``torch.device``, falling back to CPU."""
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(dtype_str: str) -> torch.dtype | None:
    if dtype_str in ("bf16", "bfloat16"):
        return torch.bfloat16
    if dtype_str in ("fp16", "float16", "half"):
        return torch.float16
    if dtype_str in ("fp32", "float32", "full"):
        return None
    raise ValueError(f"Unknown AMP dtype {dtype_str!r}")
