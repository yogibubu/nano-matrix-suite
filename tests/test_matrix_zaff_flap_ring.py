from __future__ import annotations

import numpy as np
import pytest


def _potential():
    from matrix_zaff import ZaffDissociativeFlapRingPotential, balanced_flap_stencils
    from matrix_zaff.bonded import BondOrderRadialFactor

    return ZaffDissociativeFlapRingPotential(
        ring_atoms=(0, 1, 2, 3, 4, 5),
        flap_atoms=balanced_flap_stencils((0, 1, 2, 3, 4, 5)),
        reference_flap_angles_radian=(0.20, -0.35, 0.42),
        flap_force_constants_hartree=(0.035, 0.050, 0.042),
        flap_couplings_hartree=((0, 1, 0.004), (0, 2, -0.002), (1, 2, 0.006)),
        ring_bond_factors=tuple(
            BondOrderRadialFactor(reference_distance=1.52, covalent_radius_sum=1.50)
            for _ in range(6)
        ),
        quartic_stabilizers_hartree=(0.010, 0.012, 0.009),
        parameter_source="GFN-FF/QM training data projected onto ZAFF flap form",
    )


@pytest.mark.parametrize("size", range(4, 13))
def test_balanced_flap_stencils_have_minimal_dimension(size: int) -> None:
    from matrix_zaff import balanced_flap_stencils

    stencils = balanced_flap_stencils(tuple(range(size)))
    assert len(stencils) == size - 3
    assert all(len(set(item)) == 4 for item in stencils)


def test_flap_ring_has_exact_reference_hessian_and_serialization() -> None:
    from matrix_zaff import ZaffDissociativeFlapRingPotential

    potential = _potential()
    distances = np.full(6, 1.52)
    angles = np.asarray(potential.reference_flap_angles_radian)
    value = potential.derivatives(distances, angles)

    assert value.energy == pytest.approx(0.0, abs=1.0e-15)
    assert value.gradient == pytest.approx(np.zeros(9), abs=1.0e-14)
    assert value.hessian[:6] == pytest.approx(np.zeros((6, 9)), abs=1.0e-13)
    expected = np.asarray(
        ((0.035, 0.004, -0.002), (0.004, 0.050, 0.006), (-0.002, 0.006, 0.042))
    )
    assert value.hessian[6:, 6:] == pytest.approx(expected, abs=1.0e-13)
    restored = ZaffDissociativeFlapRingPotential.from_dict(potential.to_dict())
    assert restored.to_dict() == potential.to_dict()
    assert restored.ring_bonds == ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0))


def test_flap_ring_analytic_gradient_and_hessian_match_finite_differences() -> None:
    potential = _potential()
    point = np.asarray((1.48, 1.55, 1.50, 1.57, 1.51, 1.46, 0.31, -0.18, 0.55))
    analytic = potential.derivatives(point[:6], point[6:])
    assert potential.energy(point[:6], point[6:]) == pytest.approx(analytic.energy, abs=1.0e-15)
    step = 2.0e-5
    numerical_gradient = np.empty(9)
    numerical_hessian = np.empty((9, 9))
    for index in range(9):
        plus = point.copy()
        minus = point.copy()
        plus[index] += step
        minus[index] -= step
        plus_value = potential.derivatives(plus[:6], plus[6:])
        minus_value = potential.derivatives(minus[:6], minus[6:])
        numerical_gradient[index] = (plus_value.energy - minus_value.energy) / (2.0 * step)
        numerical_hessian[:, index] = (
            plus_value.gradient - minus_value.gradient
        ) / (2.0 * step)

    assert analytic.gradient == pytest.approx(numerical_gradient, abs=2.0e-9)
    assert analytic.hessian == pytest.approx(numerical_hessian, abs=2.0e-8)
    assert analytic.hessian == pytest.approx(analytic.hessian.T, abs=1.0e-14)
    direction = np.linspace(-0.4, 0.6, 9)
    assert potential.hessian_vector_product(point[:6], point[6:], direction) == pytest.approx(
        analytic.hessian @ direction, abs=2.0e-12
    )


def test_flap_ring_switches_off_when_any_real_ring_bond_dissociates() -> None:
    potential = _potential()
    angles = np.asarray(potential.reference_flap_angles_radian) + (0.4, -0.3, 0.2)
    bonded = potential.derivatives(np.full(6, 1.52), angles)
    dissociated_distances = np.full(6, 1.52)
    dissociated_distances[2] = 30.0
    dissociated = potential.derivatives(dissociated_distances, angles)

    assert bonded.energy > 1.0e-4
    assert abs(dissociated.energy) < 1.0e-20
    assert np.linalg.norm(dissociated.gradient) < 1.0e-18
    assert np.linalg.norm(dissociated.hessian) < 1.0e-16
