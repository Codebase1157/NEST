"""Self-describing checkpoint I/O.

The checkpoint carries the model state, annotator parameters, optimiser and
scheduler state, epoch, variant, resolved config, seed, split-manifest
SHA-256, git commit, dataset protocol and environment snapshot — so that a
checkpoint alone is enough to reproduce the exact run that produced it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass(slots=True)
class CheckpointState:
    model_state_dict: dict[str, torch.Tensor]
    annotator_parameters: dict[str, torch.Tensor]
    optimizer_state_dict: dict[str, Any] | None
    scheduler_state_dict: dict[str, Any] | None
    epoch: int
    model_variant: str                         # "NEST-1" or "NEST-2"
    resolved_config: dict[str, Any]
    seed: int
    split_manifest_sha256: str
    git_commit: str
    environment: dict[str, str]
    dataset_protocol: str
    model_config: Any = None                   # typed NestConfig, set at load time
    extra: dict[str, Any] = field(default_factory=dict)


def save_checkpoint(path: str | Path, state: CheckpointState) -> str:
    """Save a checkpoint and return its SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "model_state_dict": state.model_state_dict,
        "annotator_parameters": state.annotator_parameters,
        "optimizer_state_dict": state.optimizer_state_dict,
        "scheduler_state_dict": state.scheduler_state_dict,
        "epoch": state.epoch,
        "model_variant": state.model_variant,
        "resolved_config": state.resolved_config,
        "seed": state.seed,
        "split_manifest_sha256": state.split_manifest_sha256,
        "git_commit": state.git_commit,
        "environment": state.environment,
        "dataset_protocol": state.dataset_protocol,
        "extra": state.extra,
    }
    torch.save(blob, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (path.parent / f"{path.name}.sha256").write_text(digest + "\n")
    return digest


def load_checkpoint(path: str | Path,
                    map_location: str | torch.device = "cpu") -> CheckpointState:
    blob = torch.load(Path(path), map_location=map_location)
    return CheckpointState(
        model_state_dict=blob["model_state_dict"],
        annotator_parameters=blob["annotator_parameters"],
        optimizer_state_dict=blob.get("optimizer_state_dict"),
        scheduler_state_dict=blob.get("scheduler_state_dict"),
        epoch=blob["epoch"],
        model_variant=blob["model_variant"],
        resolved_config=blob["resolved_config"],
        seed=blob["seed"],
        split_manifest_sha256=blob["split_manifest_sha256"],
        git_commit=blob["git_commit"],
        environment=blob["environment"],
        dataset_protocol=blob["dataset_protocol"],
        extra=blob.get("extra", {}),
    )
