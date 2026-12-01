"""Tests for the general three-switch SOOP ZAFF term."""

import numpy as np

from matrix_chem import Primitive, primitive_b_matrix
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_hessian_vector
from matrix_zaff.bonded import (
    BondOrderDampedOutOfPlanePotential,
    BondOrderRadialFactor,
    SinOutOfPlanePolynomial,
)


def test_sin_out_of_plane_polynomial_keeps_odd_powers() -> None:
    polynomial = SinOutOfPlanePolynomial((0.2, -0.3, 1.1, 0.4))
    chi = 0.23
    sine = np.sin(chi)
    expected = 0.2 - 0.3 * sine + 1.1 * sine**2 + 0.4 * sine**3
    np.testing.assert_allclose(polynomial.derivatives(chi).value, expected)


def test_three_switches_multiply_the_complete_soop_polynomial() -> None:
    shape = SinOutOfPlanePolynomial((0.3, -0.4, 0.9))
    switches = tuple(BondOrderRadialFactor(1.0, 1.5) for _ in range(3))
    potential = BondOrderDampedOutOfPlanePotential(*switches, shape)
    radii = (1.1, 1.2, 1.3)
    chi = 0.2
    expected = np.prod([factor.value(radius) for factor, radius in zip(switches, radii)])
    expected *= shape.derivatives(chi).value
    assert potential.energy(*radii, chi) == expected


def test_out_of_plane_basic_hessian_vector_is_analytic() -> None:
    coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 0.4]]
    )
    direction = np.random.default_rng(4).normal(size=coordinates.size)
    primitive = Primitive("out_of_plane", (0, 1, 2, 3))
    proxy = type("PrimitiveProxy", (), {"function": "U", "atoms": (1, 2, 3, 4)})()
    analytic = analytic_basic_primitive_hessian_vector(proxy, coordinates, direction)
    step = 1.0e-6
    plus = primitive_b_matrix((primitive,), coordinates + step * direction.reshape(-1, 3)).ravel()
    minus = primitive_b_matrix((primitive,), coordinates - step * direction.reshape(-1, 3)).ravel()
    numerical = (plus - minus) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=2.0e-5, atol=2.0e-8)
