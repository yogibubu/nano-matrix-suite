"""Checks for the fixed-chart H2O2 potential and its two torsion sheets."""

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/pdvci/molecular"))

from h2o2_fixed_internal_quartic import (  # noqa: E402
    SCAN, _quartic_cosine_coefficients, _raw_internal_force_tensors,
    build_model, run, scanned_torsion_profile_cm,
)
from matrix_gf.harmonic import CM_PER_HARTREE  # noqa: E402
from h2o2_fixed_internal_6d import run as run_six_coordinate  # noqa: E402
from h2o2_pdvci_6d import run as run_selected_six_coordinate  # noqa: E402


def test_local_quartic_is_unchanged_by_high_torsion_terms():
    model = build_model()
    pure = model.pure_torsion_coefficients_cm()
    coefficients = _quartic_cosine_coefficients(model.phi0)
    for power in range(5):
        expected = sum(value * CM_PER_HARTREE for indices, value in coefficients.items()
                       if indices == (0, 0, 0, 0, 0, power))
        np.testing.assert_allclose(pure[power], expected, atol=1e-10)
    assert all(sum(indices) <= 4 for indices in model.coefficients_hartree)
    assert model.high_torsion_cm.shape == (6,)


def test_fixed_field_matches_raw_internal_taylor_near_reference():
    model = build_model()
    displacement = np.array((1e-3, -7e-4, 5e-4, 6e-4, -4e-4, 8e-4))
    raw = _raw_internal_force_tensors()
    reference = (0.5 * np.einsum("ij,i,j", raw[0], displacement, displacement)
                 + np.einsum("ijk,i,j,k", raw[1], *([displacement] * 3)) / 6
                 + np.einsum("ijkl,i,j,k,l", raw[2], *([displacement] * 4)) / 24)
    actual = model.potential_cm(displacement[:5], model.phi0 + displacement[5])
    np.testing.assert_allclose(actual, reference * CM_PER_HARTREE, atol=1e-6)


def test_two_cosine_sheets_and_tunnelling_splitting():
    model = build_model()
    phi = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    bath = np.array((0.01, -0.005, 0.003, 0.002, -0.001))
    np.testing.assert_allclose(model.potential_cm(bath, phi),
                               model.potential_cm(bath, -phi), atol=1e-10)
    report = run(grid_count=128)
    assert report["two_sheet_potential_residual_cm"] < 1e-8
    assert 20 < report["tunnel_splitting_cm"] < 30
    assert report["scan_max_residual_cm"] < 12


def test_torsion_grid_convergence():
    coarse = run(grid_count=128)
    fine = run(grid_count=256)
    np.testing.assert_allclose(coarse["gaps_cm"][:6], fine["gaps_cm"][:6], atol=1e-6)


def test_scanned_dvr_profile_passes_through_saved_energies():
    model = build_model()
    with np.load(SCAN) as saved:
        angles = saved["angles_rad"]
        expected = (saved["energy_hartree"] - model.reference_energy_hartree)
    values = scanned_torsion_profile_cm(model, angles)
    np.testing.assert_array_equal(values, expected * CM_PER_HARTREE)
    refined = scanned_torsion_profile_cm(
        model, 2 * np.pi * np.arange(48) / 48)
    np.testing.assert_allclose(refined[::2], values, atol=1e-8)


def test_fixed_six_coordinate_hamiltonian_preserves_both_well_parities():
    report = run_six_coordinate(bath_cap=2, torsion_points=24, roots=4)
    assert report["matrix_dimension"] == 504
    assert report["parity_residual_cm"] < 2e-7
    np.testing.assert_allclose(report["parity_expectation"], [1, -1, 1, -1], atol=1e-8)
    assert abs(report["gaps_cm"][1] - 21.8269697) < 0.001
    assert report["scan_max_residual_cm"] == 0
    assert report["reference_metric_first_residual"] < 1e-3
    assert report["reference_metric_second_residual"] < 1e-3


def test_pdvci_selection_matches_full_six_coordinate_spectrum():
    report = run_selected_six_coordinate(bath_cap=2, torsion_points=24, roots=4)
    assert report["converged"]
    assert report["selected_states"] < report["candidate_states"] // 3
    assert report["max_absolute_level_error_cm"] < 0.001
    assert report["splitting_error_cm"] < 0.0001
    assert report["root_symmetries"] == [[1], [-1], [1], [-1]]
