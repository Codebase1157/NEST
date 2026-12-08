"""Load frozen train / val / test manifests. Refuse unverified manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def load_split(manifest_path: str | Path, split_name: str) -> list[str]:
    """Return the list of image IDs for ``split_name`` from a frozen manifest."""
    manifest = json.loads(Path(manifest_path).read_text())
    if split_name not in manifest["splits"]:
        raise KeyError(
            f"Split {split_name!r} not found in manifest {manifest_path!s}. "
            f"Available: {list(manifest['splits'])}",
        )
    return list(manifest["splits"][split_name])


def verify_split_integrity(manifest_path: str | Path, expected_sha256: str) -> None:
    """Fail closed if the manifest's SHA-256 does not match the expected digest."""
    digest = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise RuntimeError(
            "Frozen split manifest has been modified.\n"
            f"  path        : {manifest_path}\n"
            f"  expected sha: {expected_sha256}\n"
            f"  observed sha: {digest}\n"
            "Refusing to train or evaluate on an unverified manifest.",
        )
