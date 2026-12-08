"""Per-image prediction export as a `.npz` archive with provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .predict import PredictionBundle


_SCHEMA_VERSION = "nest-prediction-1.0"


def write_prediction_npz(
    output_dir: str | Path,
    image_id: str,
    split: str,
    seed: int,
    checkpoint_sha256: str,
    bundle: PredictionBundle,
    extra_meta: dict | None = None,
) -> Path:
    """Write ``{output_dir}/{image_id}.npz`` with named arrays and a provenance header."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_id}.npz"

    arrays: dict[str, np.ndarray] = {
        "phi": _np(bundle.phi),
        "u": _np(bundle.u),
        "consensus_mask": _np(bundle.consensus_mask),
        "attribute_shares": _np(bundle.attribute_shares),
    }
    for name, tensor in [
        ("probability_map", bundle.probability_map),
        ("annotator_mask", bundle.annotator_mask),
        ("style_map_S", bundle.style_map_S),
        ("ambiguity_map_A", bundle.ambiguity_map_A),
    ]:
        if tensor is not None:
            arrays[name] = _np(tensor)

    header = {
        "schema_version": _SCHEMA_VERSION,
        "image_id": image_id,
        "split": split,
        "seed": int(seed),
        "checkpoint_sha256": checkpoint_sha256,
    }
    if extra_meta:
        header.update(extra_meta)
    header_bytes = json.dumps(header, sort_keys=True).encode("utf-8")
    arrays["__header__"] = np.frombuffer(header_bytes, dtype=np.uint8)

    np.savez_compressed(out_path, **arrays)

    # Record a per-file digest in a sidecar manifest for the release gate.
    manifest = out_dir / "prediction_manifest.jsonl"
    with manifest.open("a") as f:
        f.write(json.dumps({
            "image_id": image_id,
            "file": out_path.name,
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "split": split,
            "seed": int(seed),
        }) + "\n")
    return out_path


def _np(tensor) -> np.ndarray:
    return tensor.detach().cpu().float().numpy()
