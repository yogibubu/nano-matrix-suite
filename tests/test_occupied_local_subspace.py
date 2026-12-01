"""Occupied-only local support and Pulay certification."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from matrix_gfn2.gradients import VariationalGradientTerms, assemble_variational_gradient
from matrix_gfn2.occupied_analytic_gradient import prepare_occupied_analytic_gradient
from matrix_gfn2.occupied_local_subspace import (
    MetricOccupiedSubspace, OccupiedSubspace, certify_local_occupied_support,
    relax_local_occupied_subspace, relax_metric_occupied_subspace,
    relax_metric_occupied_subspace_lbfgs,
    orthogonalize_local_occupied_subspace,
)


def test_noncanonical_occupied_weighted_density_matches_canonical_result():
    fock = np.diag((-1.2, -0.7, 0.4, 0.8))
    angle = 0.31
    occupied = np.zeros((4, 2))
    occupied[:2] = ((np.cos(angle), -np.sin(angle)),
                    (np.sin(angle), np.cos(angle)))
    support = OccupiedSubspace.from_dense(occupied, np.arange(4))
    np.testing.assert_allclose(
        support.density(), np.diag((2.0, 2.0, 0.0, 0.0)), atol=1.0e-14,
    )
    np.testing.assert_allclose(
        support.weighted_density(fock),
        np.diag((-2.4, -1.4, 0.0, 0.0)), atol=1.0e-14,
    )


def test_nonorthogonal_local_factor_preserves_projector_and_pulay_matrix():
    overlap = np.asarray(((1.0, 0.08, 0.0), (0.08, 1.0, 0.04),
                          (0.0, 0.04, 1.0)))
    coefficients = np.asarray(((1.0, 0.15), (0.0, 0.9), (0.0, 0.0)))
    fock = np.asarray(((-1.0, 0.1, 0.02), (0.1, -0.8, 0.03),
                       (0.02, 0.03, 0.4)))
    local = MetricOccupiedSubspace.from_dense(
        coefficients, overlap, np.arange(3),
    )
    metric = coefficients.T @ overlap @ coefficients
    eigenvalues, eigenvectors = np.linalg.eigh(metric)
    orthogonal = coefficients @ ((eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T)
    reference = OccupiedSubspace.from_dense(orthogonal, np.arange(3))
    assert local.fill_fraction < reference.fill_fraction
    assert local.metric_error(overlap) < 1.0e-12
    np.testing.assert_allclose(local.density(), reference.density(), atol=1.0e-12)
    np.testing.assert_allclose(
        local.weighted_density(fock), reference.weighted_density(fock),
        atol=1.0e-12,
    )


def test_sparse_local_metric_correction_matches_exact_occupied_projector():
    overlap = np.asarray(((1.0, 0.005, 0.0), (0.005, 1.0, 0.003),
                          (0.0, 0.003, 1.0)))
    coefficients = csc_matrix(np.asarray(
        ((1.002, 0.0), (0.0, 0.998), (0.0, 0.0))
    ))
    atoms = np.arange(3)
    exact = MetricOccupiedSubspace.from_dense(
        coefficients.toarray(), overlap, atoms,
    )
    corrected = orthogonalize_local_occupied_subspace(
        coefficients, csc_matrix(overlap), atoms,
        truncation_threshold=1.0e-12,
    )
    assert corrected.polynomial_order <= 4
    assert corrected.maximum_orthogonality_error <= 1.0e-8
    np.testing.assert_allclose(
        corrected.subspace.density(), exact.density(), atol=1.0e-8,
    )
    with pytest.raises(ValueError, match="did not certify"):
        orthogonalize_local_occupied_subspace(
            coefficients, overlap, atoms, maximum_order=1,
            orthogonality_tolerance=1.0e-10,
        )


def test_atom_local_occupied_support_certifies_energy_and_entire_gradient():
    fock = np.diag((-1.2, -0.7, 0.4, 0.8))
    occupied = np.asarray(((1.0, 0.0), (0.0, 1.0),
                           (1.0e-7, 0.0), (0.0, 1.0e-7)))
    occupied /= np.linalg.norm(occupied, axis=0)[None, :]
    dh = np.zeros((2, 3, 4, 4))
    dh[0, 0, 0, 2] = dh[0, 0, 2, 0] = 0.2
    dh[1, 2, 1, 3] = dh[1, 2, 3, 1] = -0.1
    ds = np.zeros_like(dh)
    ds[0, 1, 0, 2] = ds[0, 1, 2, 0] = 0.07
    terms = VariationalGradientTerms(dh, ds)

    def fock_and_energy(density):
        return fock, float(np.sum(density * fock))

    def energy_gradient(density, weighted):
        return (float(np.sum(density * fock)),
                assemble_variational_gradient(density, weighted, terms))

    certificate = certify_local_occupied_support(
        occupied, np.eye(4), np.arange(4), fock_and_energy,
        energy_gradient, thresholds=(1.0e-8,),
        maximum_gradient_error_hartree_per_bohr=1.0e-6,
    )
    assert certificate.accepted
    assert certificate.subspace.coefficients.nnz == 2
    assert certificate.subspace.shape == (4, 2)
    assert certificate.energy_error_hartree < 1.0e-12
    assert certificate.maximum_gradient_error_hartree_per_bohr < 1.0e-6
    assert certificate.orthogonality_error < 1.0e-12


def test_gradient_budget_rejects_atom_truncation_and_keeps_original_subspace():
    occupied = np.asarray(((1.0,), (1.0e-3,)))
    occupied /= np.linalg.norm(occupied)
    fock = np.diag((-1.0, 0.5))
    dh = np.zeros((1, 3, 2, 2))
    dh[0, 0, 0, 1] = dh[0, 0, 1, 0] = 1.0
    terms = VariationalGradientTerms(dh, np.zeros_like(dh))

    def fock_and_energy(density):
        return fock, float(np.sum(density * fock))

    def energy_gradient(density, weighted):
        return (float(np.sum(density * fock)),
                assemble_variational_gradient(density, weighted, terms))

    certificate = certify_local_occupied_support(
        occupied, np.eye(2), np.arange(2), fock_and_energy,
        energy_gradient, thresholds=(1.0e-5,),
        maximum_energy_error_hartree=1.0e-4,
        maximum_gradient_error_hartree_per_bohr=1.0e-5,
    )
    assert not certificate.accepted
    np.testing.assert_allclose(certificate.subspace.coefficients.toarray(), occupied)


def test_local_occupied_relaxation_reaches_stationarity_without_virtual_basis():
    fock = np.diag((-1.2, -0.8, 0.3, 0.5))
    fock[0, 2] = fock[2, 0] = 0.04
    fock[1, 3] = fock[3, 1] = 0.03
    initial = OccupiedSubspace.from_dense(np.eye(4)[:, :2], np.arange(4))
    centers = np.column_stack((np.arange(4), np.zeros((4, 2))))

    def fock_and_energy(density):
        return fock, float(np.sum(density * fock))

    local = relax_local_occupied_subspace(
        initial, np.eye(4), centers, fock_and_energy,
        radius_angstrom=4.0, residual_tolerance=1.0e-7,
    )
    assert local.converged
    assert local.subspace.coefficients.nnz == 4
    assert local.maximum_stationarity_residual < 1.0e-7
    np.testing.assert_allclose(
        local.energy_hartree, 2.0 * np.sum(np.linalg.eigvalsh(fock)[:2]),
        atol=1.0e-11,
    )
    restricted = relax_local_occupied_subspace(
        initial, np.eye(4), centers, fock_and_energy,
        radius_angstrom=0.0, residual_tolerance=1.0e-7,
    )
    assert not restricted.converged
    assert restricted.maximum_stationarity_residual > 0.03


def test_metric_occupied_relaxation_keeps_local_support_and_certifies_residual():
    fock = np.diag((-1.2, -0.8, 0.3, 0.5))
    fock[0, 2] = fock[2, 0] = 0.04
    fock[1, 3] = fock[3, 1] = 0.03
    coefficients = np.asarray(((1.0, 0.1), (0.0, 1.0),
                               (0.0, 0.0), (0.0, 0.0)))
    initial = MetricOccupiedSubspace.from_dense(
        coefficients, np.eye(4), np.arange(4),
    )
    centers = np.column_stack((np.arange(4), np.zeros((4, 2))))

    def fock_and_energy(density):
        return fock, float(np.sum(density * fock))

    local = relax_metric_occupied_subspace(
        initial, np.eye(4), centers, fock_and_energy,
        radius_angstrom=4.0, residual_tolerance=1.0e-7,
    )
    assert local.converged
    assert local.maximum_stationarity_residual < 1.0e-7
    assert local.subspace.metric_error(np.eye(4)) < 1.0e-12
    np.testing.assert_allclose(
        local.energy_hartree, 2.0 * np.sum(np.linalg.eigvalsh(fock)[:2]),
        atol=1.0e-11,
    )
    accelerated = relax_metric_occupied_subspace_lbfgs(
        initial, np.eye(4), centers, fock_and_energy,
        radius_angstrom=4.0, support_threshold=1.0e-14,
        residual_tolerance=1.0e-7,
    )
    assert accelerated.converged
    np.testing.assert_allclose(
        accelerated.energy_hartree, local.energy_hartree, atol=1.0e-10,
    )


def test_real_water_geometry_update_certifies_energy_and_gradient(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = (root / "benchmarks/matrix_gfn2_tblite_scaling/"
              "occupied_subspace_relaxation_audit.py")
    output = tmp_path / "occupied_water_certificate.json"
    subprocess.run(
        [sys.executable, str(script), "--output", str(output)],
        cwd=root, check=True, capture_output=True, text=True,
    )
    certificate = json.loads(output.read_text())
    assert certificate["accepted"]
    assert certificate["target_local_fill_fraction"] < 0.9
    assert certificate["occupied_stationarity_residual"] < 1.0e-7
    assert certificate["target_local_orthogonality_error"] < 1.0e-8
    assert abs(certificate["target_native_energy_difference_hartree"]) < 1.0e-7
    assert certificate["target_gradient_max_difference_hartree_per_bohr"] < 1.0e-6
    assert certificate["target_analytic_gradient_max_difference_hartree_per_bohr"] < 1.0e-6
    assert (
        certificate[
            "target_analytic_gradient_minus_finite_difference_max_hartree_per_bohr"
        ] < 1.0e-7
    )


def test_native_occupied_analytic_gradient_matches_dense_seven_water_result():
    from matrix_gfn2 import GFN2Calculator

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "benchmarks/matrix_gfn2_tblite_scaling"))
    try:
        from occupied_subspace_audit import seven_waters
    finally:
        sys.path.pop(0)
    symbols, xyz = seven_waters()
    calculator = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    reference = calculator.evaluate(
        xyz, compute_bond_orders=False, collect_telemetry=False,
        retain_orbitals=True,
    )
    state = reference.orbital_state
    assert state is not None
    occupation = state.alpha_occupations + state.beta_occupations
    occupied = int(np.count_nonzero(occupation > 1.0))
    factor = OccupiedSubspace.from_dense(
        state.coefficients[:, :occupied], state.ao_atom,
    )
    worker = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    overlap, _, analytic_gradient = prepare_occupied_analytic_gradient(worker, xyz)
    assert factor.orthogonality_error(overlap) < 1.0e-8
    _, gradient = analytic_gradient(factor)
    np.testing.assert_allclose(
        gradient, reference.gradient_hartree_per_bohr, atol=1.0e-7,
    )
    transformed = state.coefficients[:, :occupied].copy()
    transformed[:, 0] += 0.125 * transformed[:, 1]
    metric_factor = MetricOccupiedSubspace.from_dense(
        transformed, overlap, state.ao_atom,
    )
    metric_energy, metric_gradient = analytic_gradient(metric_factor)
    canonical_energy, _ = analytic_gradient(factor)
    assert metric_energy == pytest.approx(canonical_energy, abs=1.0e-10)
    np.testing.assert_allclose(metric_gradient, gradient, atol=1.0e-8)


def test_occupied_analytic_gradient_matches_dense_sparse_dispersion_branch():
    from matrix_gfn2 import GFN2Calculator

    root = Path(__file__).resolve().parents[1]
    lines = (root / "tests/data/occupied_glycine12_extended.xyz").read_text().splitlines()
    symbols = tuple(line.split()[0] for line in lines[2:])
    xyz = np.asarray([
        [float(value) for value in line.split()[1:]] for line in lines[2:]
    ])
    assert len(symbols) == int(lines[0]) == 87
    reference = GFN2Calculator(
        symbols, scf_convergence_mode="tblite",
        scf_energy_tolerance_hartree=1.0e-9,
        scf_mixer_tolerance=1.0e-7,
    ).evaluate(
        xyz, compute_bond_orders=False, collect_telemetry=False,
        retain_orbitals=True,
    )
    state = reference.orbital_state
    assert state is not None and reference.converged
    occupation = state.alpha_occupations + state.beta_occupations
    assert np.max(np.abs(occupation - 2.0 * np.round(occupation / 2.0))) < 1.0e-9
    occupied = int(np.count_nonzero(occupation > 1.0))
    factor = OccupiedSubspace.from_dense(
        state.coefficients[:, :occupied], state.ao_atom,
    )
    worker = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    overlap, _, analytic_gradient = prepare_occupied_analytic_gradient(worker, xyz)
    assert factor.orthogonality_error(overlap) < 1.0e-8
    energy, gradient = analytic_gradient(factor)
    assert energy == pytest.approx(reference.energy_hartree, abs=1.0e-8)
    np.testing.assert_allclose(
        gradient, reference.gradient_hartree_per_bohr, atol=1.0e-7,
    )
