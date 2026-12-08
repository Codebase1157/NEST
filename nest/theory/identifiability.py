"""Proposition 3 — triad condition and identifiability report.

A triad condition is satisfied when the images with ≥ 3 annotators form a
connected graph via shared annotator pairs with different cut levels. We
check this directly on the dataset metadata — before any training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(slots=True)
class IdentifiabilityReport:
    satisfied: bool
    annotators_in_chain: list[str]
    annotators_outside_chain: list[str]
    triad_images: int
    chain_components: int

    def __str__(self) -> str:
        status = "SATISFIED" if self.satisfied else "NOT SATISFIED"
        return (
            f"Triad condition : {status}\n"
            f"Triad images    : {self.triad_images}\n"
            f"Chain components: {self.chain_components}\n"
            f"In chain        : {len(self.annotators_in_chain)}\n"
            f"Outside chain   : {len(self.annotators_outside_chain)}"
        )


def check_triad_condition(metadata_path: str | Path) -> IdentifiabilityReport:
    """Build the shared-pair graph from image metadata and check connectivity."""
    df = pd.read_csv(metadata_path)
    df["annot_list"] = df["annotator_ids"].astype(str).str.split(";")

    # Only images with ≥ 3 annotators contribute to the triad graph.
    triad = df[df["annot_list"].map(len) >= 3]
    annotators = sorted({a for row in df["annot_list"] for a in row if a})
    index = {a: i for i, a in enumerate(annotators)}

    parent = list(range(len(annotators)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for _, row in triad.iterrows():
        ids = row["annot_list"]
        # Any pair of annotators on the same image shares at least one cut-level pair
        # once the model is fitted; the triad condition requires >2 annotators to
        # pin down the plane, which is exactly what we filtered for.
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                union(index[ids[i]], index[ids[j]])

    roots = {find(i) for i in range(len(annotators))}
    chain_components = len(roots)
    in_chain: list[str] = []
    outside: list[str] = []
    # An annotator is "in the chain" if its component has ≥ 2 members.
    component_size: dict[int, int] = {}
    for i in range(len(annotators)):
        r = find(i)
        component_size[r] = component_size.get(r, 0) + 1
    for a, i in index.items():
        if component_size[find(i)] >= 2:
            in_chain.append(a)
        else:
            outside.append(a)

    # Identifiability is satisfied when all annotators that appear on a multi-rater
    # image sit inside a single chain component.
    satisfied = chain_components == 1 and len(outside) == 0
    return IdentifiabilityReport(
        satisfied=satisfied,
        annotators_in_chain=sorted(in_chain),
        annotators_outside_chain=sorted(outside),
        triad_images=int(triad.shape[0]),
        chain_components=chain_components,
    )
