import numpy as np

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.torsional_dvr import (
    AMU_TO_ELECTRON_MASS, solve_confined_torsion_dvr,
    solve_periodic_torsion_dvr,
)


def test_periodic_dvr_recovers_free_rotor_and_dipole_selection_rule():
    count = 24
    angle = 2 * np.pi * np.arange(count) / count
    inertia = np.full(count, 16.0)
    dipole = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(count)))
    result = solve_periodic_torsion_dvr(
        np.zeros(count), inertia, dipole_au=dipole, level_count=6,
    )
    quantum = CM_PER_HARTREE / (2 * 16.0 * AMU_TO_ELECTRON_MASS)
    np.testing.assert_allclose(result.energies_cm[:5],
                               quantum * np.array((0, 1, 1, 4, 4)), atol=1e-10)
    assert result.ir_intensities_km_mol is not None
    assert np.all(result.ir_intensities_km_mol[1:3] > 0)
    assert np.max(abs(result.ir_intensities_km_mol[3:])) < 1e-10


def test_variable_inertia_geometric_term_preserves_free_ground_state():
    count = 32
    angle = 2 * np.pi * np.arange(count) / count
    inertia = 16.0 * (1.0 + 0.15 * np.cos(angle))
    result = solve_periodic_torsion_dvr(np.zeros(count), inertia)
    assert abs(result.energies_cm[0]) < 1e-9
    target = inertia**0.25
    target /= np.linalg.norm(target)
    assert abs(np.vdot(target, result.eigenvectors[:, 0])) > 1 - 1e-10


def test_confined_torsion_recovers_infinite_well_levels():
    angle = np.linspace(-np.pi / 2, np.pi / 2, 17)
    inertia = np.full_like(angle, 50.0)
    result = solve_confined_torsion_dvr(
        angle, np.zeros_like(angle), inertia,
        grid_points=1024, level_count=3,
    )
    expected = (CM_PER_HARTREE / (2 * 50 * AMU_TO_ELECTRON_MASS)
                * np.arange(1, 4)**2)
    np.testing.assert_allclose(result.energies_cm, expected, rtol=1e-5)
