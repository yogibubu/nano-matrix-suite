from __future__ import annotations

import numpy as np

from matrix_chem.primitive_coordinates import Primitive, eval_primitive, grad_primitive


def test_inverse_distance_primitives_have_exact_values_and_gradients() -> None:
    xyz = np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 2.0)), dtype=float)
    bond = Primitive("inverse_bond", (0, 1))
    cubic = Primitive("inverse_cubic_bond", (0, 1))

    assert eval_primitive(bond, xyz) == 0.5
    assert eval_primitive(cubic, xyz) == 0.125
    expected_bond = np.asarray(((0.0, 0.0, 0.25), (0.0, 0.0, -0.25)))
    expected_cubic = np.asarray(((0.0, 0.0, 0.1875), (0.0, 0.0, -0.1875)))
    np.testing.assert_allclose(grad_primitive(bond, xyz), expected_bond)
    np.testing.assert_allclose(grad_primitive(cubic, xyz), expected_cubic)
