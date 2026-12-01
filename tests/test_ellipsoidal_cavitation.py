import math

import numpy as np

from matrix_epoc.cpcm import (
    ellipsoid_surface_area_and_gradient_bohr2,
    ellipsoidal_cavitation_energy_and_gradient,
)


def test_exact_ellipsoid_area_recovers_sphere_and_analytic_gradient():
    radius = 5.0
    area, gradient = ellipsoid_surface_area_and_gradient_bohr2(
        np.full(3, radius)
    )
    assert np.isclose(area, 4.0 * math.pi * radius**2, rtol=1.0e-13)
    np.testing.assert_allclose(
        gradient,
        np.full(3, 8.0 * math.pi * radius / 3.0),
        rtol=2.0e-12,
    )


def test_triaxial_area_gradient_matches_five_point_difference():
    axes = np.asarray([9.0, 7.0, 5.0])
    _, gradient = ellipsoid_surface_area_and_gradient_bohr2(axes)
    step = 2.0e-4
    numerical = np.empty(3)
    for axis in range(3):
        offsets = []
        for multiplier in (-2.0, -1.0, 1.0, 2.0):
            displaced = axes.copy()
            displaced[axis] += multiplier * step
            offsets.append(ellipsoid_surface_area_and_gradient_bohr2(displaced)[0])
        numerical[axis] = (offsets[0] - 8.0 * offsets[1] + 8.0 * offsets[2] - offsets[3]) / (12.0 * step)
    np.testing.assert_allclose(gradient, numerical, rtol=2.0e-8, atol=2.0e-8)


def test_density_restraint_has_zero_force_at_experimental_density():
    count = 1100
    molar_mass = 18.01528
    target = 0.9970
    volume_angstrom3 = count * molar_mass / (0.602214076 * target)
    radius_angstrom = (3.0 * volume_angstrom3 / (4.0 * math.pi)) ** (1.0 / 3.0)
    axes = np.full(3, radius_angstrom * 1.8897261254578281)
    result = ellipsoidal_cavitation_energy_and_gradient(
        axes,
        surface_tension_hartree_per_bohr2=0.0,
        solvent_molecule_count=count,
        solvent_molar_mass_gram_per_mol=molar_mass,
        target_density_gram_per_cm3=target,
        density_restraint_hartree=10.0,
    )
    assert np.isclose(result.density_gram_per_cm3, target, rtol=2.0e-14)
    np.testing.assert_allclose(result.axis_gradient_hartree_per_bohr, 0.0, atol=2.0e-13)
