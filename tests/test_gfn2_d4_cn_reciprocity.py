"""Regression test for the explicit D4 coordination-potential geometry response."""

import numpy as np

from matrix_gfn2 import GFN2Calculator


def test_raw_formic_acid_hessian_is_reciprocal_with_d4_pair_response() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.2, 0.0, 0.0),
         (-0.62, 1.07, 0.0), (-0.75, -0.9, 0.0), (-1.6, 1.1, 0.0))
    )
    calculator = GFN2Calculator(("C", "O", "O", "H", "H"))
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False,
    ).orbital_state
    result = calculator.ground_state_hessian_matrix_free(state)
    assert result.reciprocity_error_hartree_per_bohr2 < 1.0e-9
