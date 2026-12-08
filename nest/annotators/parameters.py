"""Per-annotator parameter store (b_a, s_a) with stable IDs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn


@dataclass(slots=True, frozen=True)
class _IDMap:
    annotator_ids: tuple[str, ...]      # stable IDs, order defines row index
    index_by_id: dict[str, int]

    @classmethod
    def from_list(cls, ids: list[str]) -> "_IDMap":
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate annotator IDs.")
        return cls(tuple(ids), {a: i for i, a in enumerate(ids)})

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(list(self.annotator_ids), indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "_IDMap":
        return cls.from_list(json.loads(path.read_text()))


class AnnotatorParameters(nn.Module):
    """Maintain ``b_a`` and ``s_a`` per annotator, indexed by stable ID.

    Both parameters carry a 10× learning-rate multiplier in training recipes
    (see ``configs/training/default.yaml``). The ``extra_state`` dict holds the
    annotator ID list so checkpoint round-trips preserve the row order.
    """

    def __init__(self, annotator_ids: list[str], init_b: torch.Tensor | None = None,
                 init_log_s: torch.Tensor | None = None) -> None:
        super().__init__()
        self._idmap = _IDMap.from_list(annotator_ids)
        A = len(annotator_ids)
        b0 = init_b if init_b is not None else torch.zeros(A)
        ls0 = init_log_s if init_log_s is not None else torch.zeros(A)
        self.b = nn.Parameter(b0.clone())
        self.log_s = nn.Parameter(ls0.clone())

    # ---------------------------------------------------- ID ↔ index helpers
    @property
    def num_annotators(self) -> int:
        return len(self._idmap.annotator_ids)

    def index(self, annotator_id: str) -> int:
        return self._idmap.index_by_id[annotator_id]

    def indices(self, annotator_ids: list[str]) -> torch.Tensor:
        return torch.tensor([self.index(a) for a in annotator_ids], dtype=torch.long)

    def gather(self, annotator_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(b, s)`` tensors for the requested annotators."""
        idx = self.indices(annotator_ids).to(self.b.device)
        return self.b[idx], self.log_s[idx].exp()

    # --------------------------------------------------------------- state I/O
    def extra_state(self) -> dict:
        return {"annotator_ids": list(self._idmap.annotator_ids)}

    def get_extra_state(self) -> dict:
        return self.extra_state()

    def set_extra_state(self, state: dict) -> None:
        ids = state["annotator_ids"]
        if len(ids) != self.num_annotators:
            raise ValueError("Checkpoint annotator-ID length mismatch.")
        self._idmap = _IDMap.from_list(list(ids))
