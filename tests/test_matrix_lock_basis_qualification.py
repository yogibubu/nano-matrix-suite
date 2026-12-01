from pathlib import Path
import runpy
from matrix_rovib.lam_qualification import converge_lam_basis, refine_lam_grid
import numpy as np


def test_automatic_basis_checks_frequency_and_jacobian():
    surface, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py"))
    )["_fit_problem"]()
    result = converge_lam_basis(
        surface,
        request,
        dict(axes=["lam_states", "k_contraction", "response_states", "grid"], maximum_rounds=4),
    )
    assert result.report["converged"]
    assert any(r["axis"] == "grid" and r["status"] == "passed" for r in result.report["history"])
    assert not result.report["intensity_checked"]


def test_periodic_refinement_preserves_surface_and_metrics():
    surface, _ = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py"))
    )["_fit_problem"]()
    result = refine_lam_grid(surface, (19,))
    q = result.coordinates[0]
    np.testing.assert_allclose(result.potential_MHz, 20 * (1 - np.cos(q)), atol=1.0e-12)
    assert np.min(np.linalg.eigvalsh(result.F_MHz)) > 0


def test_grid_budget_exhaustion_is_not_certified():
    surface, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py"))
    )["_fit_problem"]()
    result = converge_lam_basis(
        surface, request, dict(axes=["grid"], maximum_grid_sizes=[9], maximum_rounds=1)
    )
    assert not result.report["converged"]


def test_native_fit_automatically_qualifies_before_and_after_fitting():
    from matrix_rovib import fit_lam_assigned_spectrum

    surface, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py"))
    )["_fit_problem"]()
    request["options"]["basis_convergence"] = dict(axes=["lam_states", "grid"], maximum_rounds=3)
    result = fit_lam_assigned_spectrum(surface, request).to_dict()
    assert result["success"]
    assert len(result["basis_qualification"]) == 2
    assert all(r["converged"] for r in result["basis_qualification"])


def test_joint_fit_qualifies_each_isotope_without_resetting_parameters():
    from matrix_rovib import fit_global_lam_spectra

    systems, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_joint_parallel.py"))
    )["problem"]()
    request["options"] = dict(
        workers=2, basis_convergence=dict(axes=["lam_states", "grid"], maximum_rounds=3)
    )
    result = fit_global_lam_spectra(systems, request)
    assert result["success"]
    assert abs(result["variables"][0]["value"]) < 1.0e-6
    assert len(result["basis_qualification"]) == 4
