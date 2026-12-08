"""Unit tests for the spatial item-response model."""

from __future__ import annotations

import torch

from nest.models.response_model import SpatialItemResponseModel


def _toy_fields(batch: int = 2, H: int = 32, W: int = 32):
    torch.manual_seed(0)
    phi = torch.randn(batch, 1, H, W)
    u = torch.rand(batch, 1, H, W) + 0.1
    b = torch.tensor([[-0.5, 0.0, 0.5]] * batch)
    s = torch.ones(batch, 3)
    return phi, u, b, s


def test_probabilities_are_in_unit_interval() -> None:
    phi, u, b, s = _toy_fields()
    model = SpatialItemResponseModel()
    p = model(phi, u, b, s)
    # Sigmoid of extreme logits can saturate exactly at 0 or 1 under float32;
    # the probabilistic model is still well defined on the closed interval.
    assert torch.all(p >= 0.0) and torch.all(p <= 1.0)


def test_larger_cut_level_produces_smaller_mask() -> None:
    phi, u, b, s = _toy_fields()
    model = SpatialItemResponseModel()
    p = model(phi, u, b, s)
    # Areas should be monotonically decreasing in b.
    areas = p.mean(dim=(-1, -2)).mean(dim=0)
    assert torch.all(areas[:-1] >= areas[1:])


def test_consensus_is_median_annotator_most_likely() -> None:
    phi, _, _, _ = _toy_fields()
    model = SpatialItemResponseModel()
    cons = model.consensus_mask(phi, b0=0.0)
    expected = (phi > 0.0).float()
    assert torch.equal(cons, expected)
