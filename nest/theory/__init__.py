"""Theory subpackage — numerical checks of Propositions 1, 2, 3."""
from __future__ import annotations

from .nestedness import check_nestedness_proposition_1
from .decomposition import check_decomposition_proposition_2
from .identifiability import check_triad_condition, IdentifiabilityReport
from .synthetic import generate_synthetic_scene

__all__ = [
    "check_nestedness_proposition_1",
    "check_decomposition_proposition_2",
    "check_triad_condition",
    "IdentifiabilityReport",
    "generate_synthetic_scene",
]
