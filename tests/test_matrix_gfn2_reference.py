from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from matrix_gfn2 import GFN2Calculator, evaluate_parity, qualification_status


CORPUS = Path(__file__).resolve().parents[1] / "validation" / "gfn2" / "reference_corpus.json"
XTB_CORPUS = (
    Path(__file__).resolve().parents[1] / "validation" / "gfn2" / "xtb_oracle_corpus.json"
)
XTB_REPORT = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "gfn2"
    / "matrix_xtb_oracle_report.json"
)
WORKFLOW_REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "gfn2"
    / "xtb_workflow_reference.json"
)
WORKFLOW_REPORT = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "gfn2"
    / "matrix_workflow_qualification_report.json"
)
SPARSE_REPORT = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "gfn2"
    / "matrix_sparse_solver_report.json"
)
EMBEDDING_REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "gfn2"
    / "xtb_point_charge_reference.json"
)
EMBEDDING_REPORT = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "gfn2"
    / "matrix_point_charge_report.json"
)
PERFORMANCE_REPORT = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "gfn2"
    / "matrix_performance_report.json"
)
CM5_REPORT = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "gfn2"
    / "matrix_cm5_report.json"
)
HYBRID_SOLVER_REPORT = (
    Path(__file__).resolve().parents[1]
    / "validation"
    / "gfn2"
    / "matrix_hybrid_solver_report.json"
)


def _load() -> dict[str, object]:
    return json.loads(CORPUS.read_text(encoding="utf-8"))


def test_gfn2_reference_corpus_is_integral_and_self_authenticating() -> None:
    payload = _load()
    digest = payload.pop("content_sha256")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))

    assert payload["schema"] == "matrix.gfn2.reference-corpus.v1"
    assert hashlib.sha256(canonical.encode()).hexdigest() == digest
    assert payload["oracle"]["runtime_only"] is True


def test_xtb_oracle_corpus_is_integral_and_uses_energy_consistent_forces() -> None:
    payload = json.loads(XTB_CORPUS.read_text(encoding="utf-8"))
    digest = payload.pop("content_sha256")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))

    assert payload["schema"] == "matrix.gfn2.xtb-oracle-corpus.v2"
    assert hashlib.sha256(canonical.encode()).hexdigest() == digest
    assert payload["oracle"]["name"] == "xTB executable"
    assert payload["oracle"]["accuracy"] == 0.01
    assert payload["reference_policy"]["gradient"].startswith(
        "central finite difference"
    )
    water_dimer = next(
        case for case in payload["cases"] if case["case_id"] == "water_dimer"
    )
    assert water_dimer["xtb_gradient_self_consistency_max_hartree_per_bohr"] > 1.0e-2


def test_matrix_passes_the_standalone_xtb_oracle_corpus() -> None:
    report = json.loads(XTB_REPORT.read_text(encoding="utf-8"))

    assert report["corpus_schema"] == "matrix.gfn2.xtb-oracle-corpus.v2"
    assert report["passed_cases"] == report["total_cases"] == 18
    assert report["production_parity"] is True
    for name, maximum in report["maxima"].items():
        assert maximum <= report["acceptance"][name]


def test_workflow_reference_is_integral_and_all_workflow_gates_pass() -> None:
    reference = json.loads(WORKFLOW_REFERENCE.read_text(encoding="utf-8"))
    digest = reference.pop("content_sha256")
    canonical = json.dumps(reference, sort_keys=True, separators=(",", ":"))
    report = json.loads(WORKFLOW_REPORT.read_text(encoding="utf-8"))

    assert hashlib.sha256(canonical.encode()).hexdigest() == digest
    assert reference["schema"] == "matrix.gfn2.xtb-workflow-reference.v1"
    assert len(reference["cases"]) == 4
    assert report["optimizer_trajectory_parity"] is True
    assert report["vibrational_parity"] is True
    for name, maximum in report["maxima"].items():
        assert maximum <= report["acceptance"][name]


def test_sparse_solver_certification_has_constant_local_complexity() -> None:
    report = json.loads(SPARSE_REPORT.read_text(encoding="utf-8"))

    assert report["schema"] == "matrix.gfn2.sparse-solver-certification.v1"
    assert report["certified"] is True
    assert report["constant_nonzero_scaling"] is True
    assert [case["orbitals"] for case in report["cases"]] == [32, 64, 128, 256]
    assert len({case["nonzeros_per_orbital"] for case in report["cases"]}) == 1
    assert all(
        case["projector_max_absolute_error"]
        <= report["acceptance"]["projector_max_absolute_error"]
        for case in report["cases"]
    )


def test_point_charge_embedding_passes_frozen_xtb_reference() -> None:
    reference = json.loads(EMBEDDING_REFERENCE.read_text(encoding="utf-8"))
    digest = reference.pop("content_sha256")
    canonical = json.dumps(reference, sort_keys=True, separators=(",", ":"))
    report = json.loads(EMBEDDING_REPORT.read_text(encoding="utf-8"))

    assert hashlib.sha256(canonical.encode()).hexdigest() == digest
    assert reference["oracle"]["point_charge_hardness"] == 99
    assert report["passed"] is True
    for name, error in report["errors"].items():
        assert error <= report["acceptance"][name]


def test_performance_report_certifies_parallel_cpu_and_declares_gpu_state() -> None:
    report = json.loads(PERFORMANCE_REPORT.read_text(encoding="utf-8"))

    assert report["schema"] == "matrix.gfn2.performance-qualification.v1"
    assert report["cpu"]["parallel_certified"] is True
    assert report["cpu"]["parallel_max_absolute_error"] <= 1.0e-12
    assert report["cpu"]["speedup"] >= 1.5
    assert report["diagonalization"]["float64_required"] is True
    assert set(report["diagonalization"]["implemented_gpu_paths"]) == {
        "cupy-cuda",
        "torch-cuda",
    }


def test_cm5_qualification_covers_charge_spin_and_d_shells() -> None:
    report = json.loads(CM5_REPORT.read_text(encoding="utf-8"))

    assert report["schema"] == "matrix.gfn2.cm5-qualification.v1"
    assert report["passed"] is True
    assert {case["case_id"] for case in report["cases"]} == {
        "water_equilibrium",
        "ammonium",
        "hydroxyl_radical",
        "iron_oxide",
    }
    for case in report["cases"]:
        assert case["charge_residual_electron"] <= 1.0e-10
        assert case["grid_level_2_to_3_max_absolute_electron"] <= 5.0e-5


def test_hybrid_solver_report_certifies_sp2_newton_schulz_and_fallbacks() -> None:
    report = json.loads(HYBRID_SOLVER_REPORT.read_text(encoding="utf-8"))

    assert report["schema"] == "matrix.gfn2.hybrid-solver-qualification.v1"
    assert report["passed"] is True
    assert report["open_shell_fallback_solver"] == "diagonalization"
    assert all(case["solver"] == "dense-sp2" for case in report["cases"])
    for name, maximum in report["maxima"].items():
        assert maximum <= report["acceptance"][name]


def test_gfn2_reference_seed_covers_required_scientific_regimes() -> None:
    cases = _load()["cases"]
    purposes = {purpose for case in cases for purpose in case["purpose"]}
    elements = {atom for case in cases for atom in case["atoms"]}

    assert len(cases) >= 18
    assert {
        "distorted",
        "noncovalent",
        "charged",
        "open-shell",
        "heavy-element",
        "transition-metal",
        "multipole",
        "dispersion",
    } <= purposes
    assert {"H", "C", "N", "O", "F", "Si", "Cl", "Fe", "I"} <= elements


def test_gfn2_reference_values_have_physical_shapes_and_translation_invariance() -> None:
    for case in _load()["cases"]:
        natoms = len(case["atoms"])
        coordinates = np.asarray(case["coordinates_angstrom"], dtype=float)
        gradient = np.asarray(case["gradient_hartree_per_bohr"], dtype=float)
        charges = np.asarray(case["charges_electron"], dtype=float)
        bond_orders = np.asarray(case["bond_orders"], dtype=float)

        assert coordinates.shape == (natoms, 3)
        assert gradient.shape == (natoms, 3)
        assert charges.shape == (natoms,)
        assert bond_orders.shape == (natoms, natoms)
        assert np.all(np.isfinite(coordinates))
        assert np.all(np.isfinite(gradient))
        assert np.isfinite(case["energy_hartree"])
        np.testing.assert_allclose(np.sum(gradient, axis=0), 0.0, atol=2.0e-9)
        np.testing.assert_allclose(bond_orders, bond_orders.T, atol=2.0e-12)


def test_parity_evaluator_passes_only_within_all_tolerances() -> None:
    reference = _load()["cases"][:1]
    candidate = json.loads(json.dumps(reference))
    assert evaluate_parity(reference, candidate).passed
    candidate[0]["energy_hartree"] += 3.0e-6
    assert not evaluate_parity(reference, candidate).passed


def test_completed_scientific_qualification_is_internally_consistent() -> None:
    status = qualification_status()
    assert status.production_ready
    assert not status.failed_gates
    status.require_production_ready()


def test_autonomous_integrated_iscf_reproduces_h2_energy_and_mayer_order() -> None:
    reference = _load()["cases"][0]
    result = GFN2Calculator(reference["atoms"]).evaluate(
        np.asarray(reference["coordinates_angstrom"], dtype=float)
    )

    assert result.converged
    np.testing.assert_allclose(result.energy_hartree, reference["energy_hartree"], atol=1.0e-10)
    np.testing.assert_allclose(result.charges_electron, reference["charges_electron"], atol=1.0e-12)
    np.testing.assert_allclose(result.bond_orders, reference["bond_orders"], atol=1.0e-10)


def test_optional_bond_order_analysis_does_not_change_energy_or_gradient() -> None:
    reference = _load()["cases"][0]
    coordinates = np.asarray(reference["coordinates_angstrom"], dtype=float)
    full = GFN2Calculator(reference["atoms"]).evaluate(coordinates)
    compact = GFN2Calculator(reference["atoms"]).evaluate(
        coordinates, compute_bond_orders=False
    )

    assert compact.bond_orders.shape == (0, 0)
    np.testing.assert_allclose(compact.energy_hartree, full.energy_hartree, atol=1.0e-13)
    np.testing.assert_allclose(
        compact.gradient_hartree_per_bohr,
        full.gradient_hartree_per_bohr,
        atol=2.0e-12,
    )
    np.testing.assert_allclose(compact.charges_electron, full.charges_electron, atol=1.0e-13)


def test_geometry_restart_matches_fresh_scf_energy_and_gradient() -> None:
    reference = _load()["cases"][3]
    coordinates = np.asarray(reference["coordinates_angstrom"], dtype=float)
    displaced = coordinates.copy()
    displaced[0, 0] += 1.0e-4

    derivative_scf = dict(
        scf_mixer_tolerance=1.0e-9,
        scf_energy_tolerance_hartree=1.0e-10,
    )
    trajectory = GFN2Calculator(reference["atoms"], **derivative_scf)
    trajectory.evaluate(coordinates)
    restarted = trajectory.evaluate(displaced)
    fresh = GFN2Calculator(reference["atoms"], **derivative_scf).evaluate(displaced)

    assert restarted.converged and fresh.converged
    assert restarted.iterations <= fresh.iterations
    np.testing.assert_allclose(
        restarted.energy_hartree, fresh.energy_hartree, atol=1.0e-10
    )
    np.testing.assert_allclose(
        restarted.gradient_hartree_per_bohr,
        fresh.gradient_hartree_per_bohr,
        atol=1.0e-7,
    )


def test_integrated_analytic_gradient_is_the_total_energy_derivative() -> None:
    reference = _load()["cases"][3]
    calculator = GFN2Calculator(
        reference["atoms"],
        scf_mixer_tolerance=1.0e-9,
        scf_energy_tolerance_hartree=1.0e-10,
    )
    coordinates = np.asarray(reference["coordinates_angstrom"], dtype=float) / 0.529177210903
    direction = np.asarray(((0.2, -0.1, 0.3), (-0.4, 0.2, 0.1), (0.2, -0.1, -0.4)))
    direction /= np.linalg.norm(direction)
    step = 1.0e-5
    center = calculator._single_point(coordinates)
    positive = calculator._single_point(coordinates + step * direction)
    negative = calculator._single_point(coordinates - step * direction)
    numerical = (positive.energy_hartree - negative.energy_hartree) / (2.0 * step)
    analytic = float(np.sum(center.gradient_hartree_per_bohr * direction))

    assert center.converged and positive.converged and negative.converged
    np.testing.assert_allclose(analytic, numerical, atol=1.0e-8)


def test_point_charge_embedding_is_variational_and_obeys_action_reaction() -> None:
    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.02, -0.03, 0.01), (0.91, 0.08, 0.42), (-0.69, -0.12, 0.62))
    )
    point_coordinates = np.asarray(((2.4, -0.7, 0.5), (-2.1, 0.8, -0.4)))
    point_charges = (0.35, -0.25)
    calculator = GFN2Calculator(
        atoms,
        point_charges_electron=point_charges,
        point_charge_coordinates_angstrom=point_coordinates,
        scf_mixer_tolerance=1.0e-9,
        scf_energy_tolerance_hartree=1.0e-10,
    )
    result = calculator.evaluate(coordinates)
    step_bohr = 2.0e-5
    step_angstrom = step_bohr * 0.529177210903

    positive = coordinates.copy()
    negative = coordinates.copy()
    positive[1, 2] += step_angstrom
    negative[1, 2] -= step_angstrom
    numerical_qm = (
        calculator.evaluate(positive).energy_hartree
        - calculator.evaluate(negative).energy_hartree
    ) / (2.0 * step_bohr)

    positive_points = point_coordinates.copy()
    negative_points = point_coordinates.copy()
    positive_points[0, 1] += step_angstrom
    negative_points[0, 1] -= step_angstrom
    positive_calculator = GFN2Calculator(
        atoms,
        point_charges_electron=point_charges,
        point_charge_coordinates_angstrom=positive_points,
        scf_mixer_tolerance=1.0e-9,
        scf_energy_tolerance_hartree=1.0e-10,
    )
    negative_calculator = GFN2Calculator(
        atoms,
        point_charges_electron=point_charges,
        point_charge_coordinates_angstrom=negative_points,
        scf_mixer_tolerance=1.0e-9,
        scf_energy_tolerance_hartree=1.0e-10,
    )
    numerical_point = (
        positive_calculator.evaluate(coordinates).energy_hartree
        - negative_calculator.evaluate(coordinates).energy_hartree
    ) / (2.0 * step_bohr)

    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr[1, 2], numerical_qm, atol=2.0e-8
    )
    np.testing.assert_allclose(
        result.point_charge_gradient_hartree_per_bohr[0, 1],
        numerical_point,
        atol=2.0e-8,
    )
    np.testing.assert_allclose(
        np.sum(result.gradient_hartree_per_bohr, axis=0)
        + np.sum(result.point_charge_gradient_hartree_per_bohr, axis=0),
        0.0,
        atol=2.0e-9,
    )


def test_gfn2_rejects_cm5_and_reports_charge_conserving_scc_charges() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284), (-0.758602, 0.0, 0.504284))
    )
    calculator = GFN2Calculator(("O", "H", "H"))
    with pytest.raises(ValueError, match="does not compute CM5"):
        calculator.evaluate(coordinates, compute_cm5=True)
    result = calculator.evaluate(coordinates)
    assert result.hirshfeld_charges_electron is None
    assert result.cm5_charges_electron is None
    np.testing.assert_allclose(np.sum(result.charges_electron), 0.0, atol=1.0e-12)
    assert result.charges_electron[1] == pytest.approx(
        result.charges_electron[2], abs=1.0e-10
    )


def test_cpu_diagonalizer_backends_preserve_gfn2_result() -> None:
    coordinates = np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37)))
    numpy_result = GFN2Calculator(("H", "H"), diagonalizer_backend="numpy").evaluate(
        coordinates
    )
    scipy_result = GFN2Calculator(("H", "H"), diagonalizer_backend="scipy").evaluate(
        coordinates
    )

    np.testing.assert_allclose(
        scipy_result.energy_hartree, numpy_result.energy_hartree, atol=2.0e-12
    )
    np.testing.assert_allclose(
        scipy_result.gradient_hartree_per_bohr,
        numpy_result.gradient_hartree_per_bohr,
        atol=2.0e-11,
    )
