from __future__ import annotations

import numpy as np

from matrix_rovib import curvilinear_tunneling_manifold_surface, solve_lam_basis
from matrix_rovib.lam_fit import (
    _apply_lam_variables,
    _lam_direction_action,
    _lam_variable,
    _surface_parameter_direction,
)
from matrix_rovib.lam_rotation import _apply_lam_hamiltonian
from matrix_smith import build_curvilinear_tunneling_manifold, select_tunneling_subspace


def _synthetic_manifold():
    axes = (np.linspace(-1.0, 1.0, 5), np.linspace(-0.5, 0.5, 5))
    reference = np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), dtype=float)
    geometries = np.empty((5, 5, 4, 3))
    energies = np.empty((5, 5))
    for first, reaction in enumerate(axes[0]):
        for second, transverse in enumerate(axes[1]):
            geometry = reference.copy()
            geometry[1, 0] += 0.2 * reaction
            geometry[2, 1] += 0.15 * reaction
            geometry[3, 2] += 0.25 * transverse
            geometry[2, 2] += 0.1 * transverse
            geometries[first, second] = geometry
            energies[first, second] = (
                0.001 * (reaction * reaction - 0.5) ** 2 + 0.002 * transverse**2
            )
    return build_curvilinear_tunneling_manifold(
        axes,
        geometries,
        energies,
        (12.0, 1.0, 1.0, 16.0),
        center_indices=(2, 2),
        labels=("reaction", "bend"),
    )


def test_smith_manifold_retains_a_positive_full_metric_and_lock_uses_it():
    manifold = _synthetic_manifold()
    assert np.min(np.linalg.eigvalsh(manifold.kinetic_metric)) > 0.0
    surface = curvilinear_tunneling_manifold_surface(manifold, grid_sizes=(5, 5))
    assert surface.dimension == 2
    assert np.max(np.abs(surface.F_MHz[..., 0, 1])) > 0.0
    basis = solve_lam_basis(surface, state_count=4)
    residual = basis.hamiltonian_MHz @ basis.vectors - basis.vectors * basis.energies_MHz
    assert np.max(np.abs(residual)) < 1.0e-6


def test_transverse_selection_uses_curvature_weighted_soft_modes():
    selection = select_tunneling_subspace(
        np.diag((-1.0, 0.2, 0.5, 1.0)),
        (1.0, 0.0, 0.0, 0.0),
        path_curvature_direction=(0.0, 2.0, 1.0, 0.0),
        maximum_transverse_modes=2,
    )
    assert selection.vectors.shape == (4, 3)
    assert selection.eigenvalues == (0.2, 0.5)
    assert selection.selection_scores[0] > selection.selection_scores[1]


def test_full_confined_metric_discretization_is_hermitian_and_positive():
    surface = curvilinear_tunneling_manifold_surface(
        _synthetic_manifold(), grid_sizes=(5, 5)
    )
    size = int(np.prod(surface.grid_shape))
    matrix = _apply_lam_hamiltonian(
        surface, np.eye(size, dtype=complex), potential=surface.potential_MHz.reshape(-1)
    )
    kinetic = matrix - np.diag(surface.potential_MHz.reshape(-1))
    assert np.max(np.abs(matrix - matrix.conj().T)) < 1.0e-9
    assert np.min(np.linalg.eigvalsh(kinetic)) > -1.0e-8


def test_full_confined_metric_has_consistent_analytic_fit_response():
    surface = curvilinear_tunneling_manifold_surface(
        _synthetic_manifold(), grid_sizes=(5, 5)
    )
    variable = _lam_variable(
        {"name": "metric", "path": "F.scale", "initial": 1.0}, surface, 0
    )
    direction = _surface_parameter_direction(surface, (variable,), np.ones(1), 0)
    rng = np.random.default_rng(4)
    vector = rng.normal(size=25) + 1j * rng.normal(size=25)
    analytic = _lam_direction_action(surface, direction, vector)
    step = 1.0e-5
    high = _apply_lam_variables(surface, (variable,), np.asarray([1.0 + step]))
    low = _apply_lam_variables(surface, (variable,), np.asarray([1.0 - step]))
    central = (
        _apply_lam_hamiltonian(high, vector, potential=high.potential_MHz.reshape(-1))
        - _apply_lam_hamiltonian(low, vector, potential=low.potential_MHz.reshape(-1))
    ) / (2.0 * step)
    np.testing.assert_allclose(analytic[:, 0], central, rtol=2.0e-8, atol=1.0e-5)
