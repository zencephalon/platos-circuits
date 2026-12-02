"""Cross-family circuit rotation and closed-form weight imprinting toolkit."""

from .geometry import (
    WhitenedProcrustesMap,
    linear_cka,
    paired_layers,
    principal_angles,
    random_orthogonal_map,
    representation_diagnostics,
)
from .stats import bootstrap_ci, exact_mcnemar_p, permutation_test_paired
from .woodbury import remove_direction, solve_woodbury_update

__all__ = [
    "WhitenedProcrustesMap",
    "bootstrap_ci",
    "exact_mcnemar_p",
    "linear_cka",
    "paired_layers",
    "permutation_test_paired",
    "principal_angles",
    "random_orthogonal_map",
    "remove_direction",
    "representation_diagnostics",
    "solve_woodbury_update",
]
