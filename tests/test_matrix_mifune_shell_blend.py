from __future__ import annotations

import numpy as np
import pytest


def _policy():
    from matrix_mifune import MultiResolutionShells

    return MultiResolutionShells(
        (
            "flexible atomistic",
            "rigid atomistic",
            "orientable point dipole",
            "dielectric continuum",
        ),
        (4.0, 8.0, 12.0),
        (2.0, 2.0, 2.0),
    )


def test_radial_shell_weights_have_c2_partition_of_unity():
    policy = _policy()
    radii = np.asarray(
        (2.9, 3.0, 3.5, 4.0, 4.5, 5.0, 5.1, 7.0, 8.0, 9.0, 11.0, 12.0, 13.0)
    )
    centers = np.column_stack((radii, np.zeros((len(radii), 2))))
    field = policy.radial_field(centers, np.zeros(3))

    np.testing.assert_allclose(np.sum(field.assignment.weights, axis=1), 1.0)
    np.testing.assert_allclose(
        np.sum(field.first_derivative_per_bohr, axis=1),
        0.0,
        atol=2.0e-14,
    )
    np.testing.assert_allclose(
        np.sum(field.second_derivative_per_bohr2, axis=1),
        0.0,
        atol=2.0e-14,
    )
    endpoint = np.isin(radii, (3.0, 5.0, 7.0, 9.0, 11.0, 13.0))
    np.testing.assert_allclose(field.first_derivative_per_bohr[endpoint], 0.0)
    np.testing.assert_allclose(field.second_derivative_per_bohr2[endpoint], 0.0)


@pytest.mark.parametrize("radius", (3.25, 4.0, 4.75, 7.25, 8.0, 11.5, 12.0))
def test_switching_force_is_the_gradient_of_the_blended_hamiltonian(radius):
    policy = _policy()
    stiffness = np.asarray((0.7, 1.1, 0.3, 0.05))
    offsets = np.asarray((0.2, -0.1, 0.4, -0.3))

    def evaluate(center_x, origin_x=0.0):
        separation = center_x - origin_x
        center = np.asarray(((center_x, 0.0, 0.0),))
        origin = np.asarray((origin_x, 0.0, 0.0))
        field = policy.radial_field(center, origin)
        energy = (0.5 * stiffness * separation**2 + offsets)[None, :]
        center_gradient = np.zeros((1, 4, 3))
        center_gradient[0, :, 0] = stiffness * separation
        solute_gradient = -center_gradient
        return policy.conservative_blend(
            field,
            energy,
            center_gradient,
            solute_gradient,
        )

    result = evaluate(radius)
    step = 1.0e-6
    finite_center = (
        evaluate(radius + step).energy_hartree
        - evaluate(radius - step).energy_hartree
    ) / (2.0 * step)
    finite_origin = (
        evaluate(radius, step).energy_hartree
        - evaluate(radius, -step).energy_hartree
    ) / (2.0 * step)

    assert result.solvent_center_gradient_hartree_per_bohr[0, 0] == pytest.approx(
        finite_center,
        rel=2.0e-9,
        abs=2.0e-9,
    )
    assert result.solute_center_gradient_hartree_per_bohr[0] == pytest.approx(
        finite_origin,
        rel=2.0e-9,
        abs=2.0e-9,
    )
    assert (
        result.solvent_center_gradient_hartree_per_bohr[0, 0]
        + result.solute_center_gradient_hartree_per_bohr[0]
    ) == pytest.approx(0.0, abs=2.0e-12)
