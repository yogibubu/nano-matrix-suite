"""Small numerical controls for newly reconciled ZAFF4 operations."""
from types import SimpleNamespace
from math import factorial

import numpy as np
import pytest

from matrix_architect.asymptotic_pic import AsymptoticPicFactor
from matrix_architect.native_modal_derivatives import (
    native_modal_derivative_design, complete_native_quartic_catalog,
)
from matrix_architect.native_coupling_pruning import prune_native_couplings


@pytest.mark.parametrize("degree", [3, 4])
def test_sparse_native_derivative_product_rule(degree):
    first = np.eye(4)
    second = np.zeros((4, 4, 4))
    term = tuple(AsymptoticPicFactor(i, "inverse_distance") for i in range(degree))
    keys = [tuple(range(degree)), tuple([0]*degree)]
    matrix = native_modal_derivative_design(first, second, [term], keys)
    np.testing.assert_allclose(matrix[:, 0], [1., 0.])
    diagonal = (AsymptoticPicFactor(0, "inverse_distance", degree),)
    matrix = native_modal_derivative_design(first, second, [diagonal], keys)
    assert matrix[1, 0] == factorial(degree)


def test_four_distinct_primitives_are_recovered_without_invented_measurements():
    primitives = [SimpleNamespace(kind="bond") for _ in range(4)]
    factors, report = complete_native_quartic_catalog(primitives, np.eye(4), ())
    assert report["native_coordinate_rank"] == 4
    assert report["unmeasured_derivative_observations_added"] == 0
    assert any(len(term) == 4 and all(f.power == 1 for f in term) for term in factors)
    with pytest.raises(ValueError, match="span"):
        complete_native_quartic_catalog(primitives, np.zeros((4, 4)), ())


def test_coupling_pruning_preserves_independent_observable_gates():
    design = np.eye(2)
    coefficients = np.array([1., 1e-6])
    accepted = prune_native_couplings(design, coefficients, coefficients, row_tolerances=1e-3,
        rank_reduce=False, validation_design=design, validation_target=coefficients,
        validation_tolerances=1e-3)
    assert accepted.removed_indices == (1,)
    assert accepted.report["reduction_accepted"]
    assert accepted.report["physical_field_qualified"] is False
    protected = prune_native_couplings(design, coefficients, coefficients, row_tolerances=1e-3,
        rank_reduce=False, validation_design=np.diag([1., 1e6]),
        validation_target=np.array([1., 1.]), validation_tolerances=1e-3)
    assert protected.removed_indices == ()
