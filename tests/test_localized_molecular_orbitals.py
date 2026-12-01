"""Exact-density occupied/virtual orbital-localization contracts."""

import numpy as np
import pytest
from scipy.linalg import eigh

from matrix_gfn2.localized_molecular_orbitals import localize_molecular_orbitals


def test_localization_recovers_atomic_occupied_and_virtual_orbitals():
    angle = 0.37
    cosine, sine = np.cos(angle), np.sin(angle)
    coefficients = np.eye(4)
    for left, right in ((0, 2), (1, 3)):
        coefficients[:, left] = cosine * np.eye(4)[:, left] + sine * np.eye(4)[:, right]
        coefficients[:, right] = -sine * np.eye(4)[:, left] + cosine * np.eye(4)[:, right]
    atoms = np.asarray((0, 0, 1, 1))
    occupations = np.asarray((2.0, 0.0, 2.0, 0.0))
    result = localize_molecular_orbitals(
        coefficients, np.eye(4), atoms, occupations,
    )
    assert result.objective_after > result.objective_before + 0.5
    np.testing.assert_allclose(result.coefficients.T @ result.coefficients,
                               np.eye(4), atol=1.0e-12)
    np.testing.assert_allclose((result.coefficients * occupations) @ result.coefficients.T,
                               (coefficients * occupations) @ coefficients.T,
                               atol=1.0e-12)
    assert result.density_error < 1.0e-12
    assert np.min(np.max(result.atom_populations, axis=0)) > 0.999999


def test_nonorthogonal_overlap_and_fractional_occupations_preserve_density():
    overlap = np.asarray(((1.0, 0.12, 0.0, 0.0),
                          (0.12, 1.0, 0.0, 0.0),
                          (0.0, 0.0, 1.0, 0.08),
                          (0.0, 0.0, 0.08, 1.0)))
    eigenvalues, eigenvectors = eigh(overlap)
    orthogonalizer = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
    angle = 0.31
    rotation = np.eye(4)
    rotation[np.ix_((0, 2), (0, 2))] = (
        (np.cos(angle), -np.sin(angle)),
        (np.sin(angle), np.cos(angle)),
    )
    coefficients = orthogonalizer @ rotation
    occupations = np.asarray((2.0, 0.3, 2.0, 0.1))
    result = localize_molecular_orbitals(
        coefficients, overlap, np.asarray((0, 0, 1, 1)), occupations,
    )
    assert result.objective_after >= result.objective_before
    np.testing.assert_allclose(result.coefficients.T @ overlap @ result.coefficients,
                               np.eye(4), atol=1.0e-12)
    np.testing.assert_allclose((result.coefficients * occupations) @ result.coefficients.T,
                               (coefficients * occupations) @ coefficients.T,
                               atol=1.0e-12)
    # Distinct fractional occupations must not be rotated together.
    np.testing.assert_allclose(result.coefficients[:, (1, 3)], coefficients[:, (1, 3)])


def test_localization_response_tracks_orbital_centers_and_transform_analytically():
    atoms = np.asarray((0, 0, 1, 1))
    occupations = np.asarray((2.0, 0.0, 2.0, 0.0))
    overlap = np.asarray(((1.0, 0.08, 0.0, 0.0),
                          (0.08, 1.0, 0.0, 0.0),
                          (0.0, 0.0, 1.0, 0.06),
                          (0.0, 0.0, 0.06, 1.0)))
    root_values, root_vectors = eigh(overlap)
    inverse_root = (root_vectors / np.sqrt(root_values)) @ root_vectors.T

    def orbitals(angle):
        rotation = np.eye(4)
        derivative = np.zeros((4, 4))
        for left, right in ((0, 2), (1, 3)):
            cosine, sine = np.cos(angle), np.sin(angle)
            rotation[np.ix_((left, right), (left, right))] = (
                (cosine, -sine), (sine, cosine),
            )
            derivative[left, left] = -sine
            derivative[right, right] = -sine
            derivative[left, right] = -cosine
            derivative[right, left] = cosine
        return inverse_root @ rotation, inverse_root @ derivative

    angle = 0.37
    coefficient, d_coefficient = orbitals(angle)
    analytic = localize_molecular_orbitals(
        coefficient, overlap, atoms, occupations,
        coefficient_derivative=d_coefficient[None, :, :],
        overlap_derivative=np.zeros((1, 4, 4)),
    )
    assert analytic.coefficient_derivative is not None
    assert analytic.transform is not None and analytic.transform_derivative is not None
    assert analytic.atom_population_derivative is not None

    step = 1.0e-5
    plus, _ = orbitals(angle + step)
    minus, _ = orbitals(angle - step)
    localized_plus = localize_molecular_orbitals(plus, overlap, atoms, occupations)
    localized_minus = localize_molecular_orbitals(minus, overlap, atoms, occupations)
    coefficient_fd = (localized_plus.coefficients - localized_minus.coefficients) / (2.0 * step)
    transform_plus = plus.T @ overlap @ localized_plus.coefficients
    transform_minus = minus.T @ overlap @ localized_minus.coefficients
    transform_fd = (transform_plus - transform_minus) / (2.0 * step)
    population_fd = (localized_plus.atom_populations - localized_minus.atom_populations) / (2.0 * step)
    np.testing.assert_allclose(analytic.coefficient_derivative[0], coefficient_fd, atol=2.0e-7)
    np.testing.assert_allclose(analytic.transform_derivative[0], transform_fd, atol=2.0e-7)
    np.testing.assert_allclose(analytic.atom_population_derivative[:, :, 0], population_fd, atol=2.0e-7)


def test_localization_rejects_nonorthonormal_orbitals():
    with pytest.raises(ValueError, match="invalid"):
        localize_molecular_orbitals(np.ones((2, 2)), np.eye(2),
                                    np.asarray((0, 1)), np.asarray((2.0, 0.0)))


def test_cholesky_population_route_avoids_overlap_eigensolve(monkeypatch):
    import matrix_gfn2.localized_molecular_orbitals as localization_module

    def forbidden(*_args, **_kwargs):
        raise AssertionError("global overlap eigensolve was called")

    monkeypatch.setattr(localization_module, "eigh", forbidden)
    result = localize_molecular_orbitals(
        np.eye(4), np.eye(4), np.asarray((0, 0, 1, 1)),
        np.asarray((2.0, 0.0, 2.0, 0.0)),
        population_scheme="cholesky",
    )
    assert result.density_error == 0.0


def test_compiled_jacobi_matches_python_backend():
    pytest.importorskip("numba")
    angle = 0.29
    rotation = np.eye(6)
    for left, right in ((0, 3), (1, 4), (2, 5)):
        rotation[np.ix_((left, right), (left, right))] = (
            (np.cos(angle), -np.sin(angle)),
            (np.sin(angle), np.cos(angle)),
        )
    atoms = np.asarray((0, 0, 1, 1, 2, 2))
    occupations = np.asarray((2.0, 2.0, 0.0, 2.0, 2.0, 0.0))
    python = localize_molecular_orbitals(
        rotation, np.eye(6), atoms, occupations, backend="python",
    )
    compiled = localize_molecular_orbitals(
        rotation, np.eye(6), atoms, occupations, backend="numba",
    )
    np.testing.assert_allclose(compiled.atom_populations, python.atom_populations,
                               atol=1.0e-12)
    np.testing.assert_allclose(compiled.coefficients, python.coefficients,
                               atol=1.0e-12)
    assert compiled.rotations == python.rotations


def test_localized_orbitals_feed_progressive_interfragment_rotations():
    rotations = pytest.importorskip("matrix_gfn2.hybrid_orbital_rotations")
    solve_from_localized_molecular_orbitals = rotations.solve_from_localized_molecular_orbitals
    angle = 0.33
    coefficients = np.eye(4)
    for left, right in ((0, 1), (2, 3)):
        coefficients[np.ix_((left, right), (left, right))] = (
            (np.cos(angle), -np.sin(angle)),
            (np.sin(angle), np.cos(angle)),
        )
    hamiltonian = np.diag((-1.0, -0.8, 0.6, 0.9))
    hamiltonian[0, 2] = hamiltonian[2, 0] = 0.08

    def fock_and_energy(density):
        return hamiltonian, float(np.sum(density * hamiltonian))

    localized, result = solve_from_localized_molecular_orbitals(
        coefficients, np.eye(4), np.asarray((0, 1, 0, 1)),
        np.asarray((0, 1)),
        np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))),
        2, fock_and_energy, radii_angstrom=(0.0, 2.0),
        max_cycles_per_radius=20,
    )
    assert localized.objective_after >= localized.objective_before
    assert localized.density_error < 1.0e-12
    assert result.energy <= fock_and_energy((coefficients[:, :2] * 2.0)
                                            @ coefficients[:, :2].T)[1]
    assert result.converged
