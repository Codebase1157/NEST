"""Regression test for Proposition 1 — predicted masks are nested."""

from __future__ import annotations

import pytest
import torch

from nest.theory.nestedness import check_nestedness_proposition_1


pytestmark = pytest.mark.regression


def test_nestedness_on_random_evidence() -> None:
    torch.manual_seed(0)
    phi = torch.randn(1, 1, 128, 128)
    cuts = torch.tensor([-1.5, -0.5, 0.0, 0.5, 1.5])
    assert check_nestedness_proposition_1(phi, cuts)


def test_nestedness_is_sensitive_to_unordered_input() -> None:
    torch.manual_seed(1)
    phi = torch.randn(1, 1, 64, 64)
    # Cut levels do not need to arrive sorted; the checker sorts them.
    cuts = torch.tensor([0.5, -1.5, 1.5, -0.5, 0.0])
    assert check_nestedness_proposition_1(phi, cuts)
