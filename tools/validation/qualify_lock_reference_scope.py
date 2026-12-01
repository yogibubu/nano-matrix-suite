#!/usr/bin/env python3
"""Freeze the expanded LOCK scientific scope and its numerical evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from matrix_rovib import (
    G36TwoTopAction,
    InternalRotorLAM,
    MultiTopRAMParameters,
    curvilinear_tunneling_manifold_surface,
    ram_multi_top_surface,
    solve_lam_basis,
    solve_lam_rotation,
)
from matrix_smith import build_curvilinear_tunneling_manifold, select_tunneling_subspace


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "docs/reports/lock_reference_scope_qualification_20261018.json"


def _read(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def _sha256(relative: str) -> str:
    digest = hashlib.sha256()
    with (ROOT / relative).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _permutation(size: int, *cycles: tuple[int, ...]) -> tuple[int, ...]:
    images = list(range(size))
    for cycle in cycles:
        for index, source in enumerate(cycle):
            images[source] = cycle[(index + 1) % len(cycle)]
    return tuple(images)


def _g36_production_case() -> dict[str, Any]:
    action = G36TwoTopAction.from_generators(
        rotor_a_cycle=_permutation(6, (0, 1, 2)),
        rotor_b_cycle=_permutation(6, (3, 4, 5)),
        top_exchange=_permutation(6, (0, 3), (1, 4), (2, 5)),
        simultaneous_torsion_reversal=_permutation(6, (1, 2), (4, 5)),
    )
    top = InternalRotorLAM("methyl", 1000.0, (0.0, 0.0, 0.0), 100.0)
    surface = ram_multi_top_surface(
        MultiTopRAMParameters(2000.0, 2000.0, 2000.0, (top, top)),
        grid_sizes=(3, 3),
    )
    result = solve_lam_rotation(
        surface,
        j_values=(0, 1),
        lam_state_count=9,
        rovibrational_symmetry=action.dvr_lam_rotation_symmetry((3, 3), (0, 1)),
    )
    labels = sorted({
        level.rovibrational_irrep
        for block in result.blocks.values()
        for level in block.levels
        if level.rovibrational_irrep is not None
    })
    dipole = dict(action.dipole_component_irreps())
    rules = {
        axis: action.electric_dipole_allowed("A1A1", irrep, axis)
        for axis, irrep in dipole.items()
    }
    passed = (
        "symmetry-blocked" in result.diagonalizer_backends
        and result.hermiticity_error_MHz < 1.0e-9
        and len(labels) == 9
        and all(rules.values())
    )
    return {
        "passed": passed,
        "group_order": len(action.operations),
        "production_basis_dimension": 27,
        "resolved_irreps": labels,
        "dipole_component_irreps": dipole,
        "identity_to_dipole_irrep_allowed": rules,
        "hermiticity_error_MHz": result.hermiticity_error_MHz,
        "scope": "exact G36 projection of the production contracted product-DVR solver",
    }


def _manifold_case() -> dict[str, Any]:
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
    manifold = build_curvilinear_tunneling_manifold(
        axes,
        geometries,
        energies,
        (12.0, 1.0, 1.0, 16.0),
        center_indices=(2, 2),
        labels=("reaction", "bend"),
    )
    selection = select_tunneling_subspace(
        np.diag((-1.0, 0.2, 0.5, 1.0)),
        (1.0, 0.0, 0.0, 0.0),
        path_curvature_direction=(0.0, 2.0, 1.0, 0.0),
        maximum_transverse_modes=2,
    )
    surface = curvilinear_tunneling_manifold_surface(manifold, grid_sizes=(5, 5))
    basis = solve_lam_basis(surface, state_count=4)
    residual = float(np.max(np.abs(
        basis.hamiltonian_MHz @ basis.vectors - basis.vectors * basis.energies_MHz
    )))
    minimum_metric = float(np.min(np.linalg.eigvalsh(manifold.kinetic_metric)))
    off_diagonal = float(np.max(np.abs(surface.F_MHz[..., 0, 1])))
    return {
        "passed": minimum_metric > 0.0 and off_diagonal > 0.0 and residual < 1.0e-6,
        "dimension": surface.dimension,
        "selected_transverse_eigenvalues": list(selection.eigenvalues),
        "selected_transverse_scores": list(selection.selection_scores),
        "minimum_metric_eigenvalue": minimum_metric,
        "maximum_off_diagonal_kinetic_coefficient_MHz": off_diagonal,
        "maximum_eigenpair_residual_MHz": residual,
        "scope": "synthetic numerical qualification of the general two-dimensional contract",
    }


def build_report() -> dict[str, Any]:
    integrated_path = "docs/reports/lock_integrated_scientific_workflow_qualification_20261018.json"
    suite_path = "docs/reports/lock_scientific_qualification_suite4_20261016.json"
    two_mf_path = "docs/reports/lock_qm_predicate_refinement_20261017.json"
    dmtp_path = "examples/lock/dmtp_pi_qm/qm_predicate_refinement/report.json"
    dmtp_split_path = "examples/lock/dmtp_pi_qm/qm_predicate_refinement/pi2_rotation/split_diagnosis.json"
    malon_path = "docs/reports/lock_malonaldehyde_end_to_end_20261017.json"
    ram_perf_path = "docs/reports/lock_ch3sh_ram36_performance_20261016.json"
    multi_perf_path = "docs/reports/lock_multi_lam_jacobian_performance_20261016.json"
    dme_audit_path = "docs/reports/lock_dme_cdms_catalog_audit_20261018.json"
    dme_observed_path = "examples/lock/dme_g36_2009/import_report.json"
    molecular_manifold_path = "docs/reports/lock_fad_multidimensional_qualification_20261018.json"
    uncertainty_path = "docs/reports/lock_predictive_uncertainty_qualification_20261018.json"
    source_paths = (
        integrated_path, suite_path, two_mf_path, dmtp_path, dmtp_split_path,
        malon_path, ram_perf_path, multi_perf_path, dme_audit_path,
        dme_observed_path, molecular_manifold_path, uncertainty_path,
    )
    integrated = _read(integrated_path)
    suite = _read(suite_path)
    two_mf = _read(two_mf_path)
    dmtp = _read(dmtp_path)
    dmtp_split = _read(dmtp_split_path)
    malon = _read(malon_path)
    ram_perf = _read(ram_perf_path)
    multi_perf = _read(multi_perf_path)
    dme_audit = _read(dme_audit_path)
    dme_observed = _read(dme_observed_path)
    molecular_manifold = _read(molecular_manifold_path)
    uncertainty = _read(uncertainty_path)

    qc_cases = {
        "2-methylfuran": {
            "qm_initial_validation_rms_MHz": two_mf["initial_validation_rms_MHz"],
            "refined_validation_rms_MHz": two_mf["fit"]["metrics"]["validation_rms_MHz"],
            "data_rank": two_mf["fit"]["metrics"]["data_rank"],
            "augmented_rank": two_mf["fit"]["metrics"]["augmented_rank"],
            "interpretation": "full rank, but this small holdout does not improve after refinement",
        },
        "2,5-dimethylthiophene": {
            "initial_holdout_rms_kHz": dmtp["held_out_RMS_kHz"],
            "higher_order_holdout_rms_kHz": dmtp_split["converged_training_fit"]["held_out_RMS_kHz"],
            "XIAM_holdout_rms_kHz": dmtp_split["converged_training_fit"]["XIAM_held_out_RMS_kHz"],
            "parameter_count": dmtp["parameter_count"],
            "interpretation": "held-out components were inspected during development and are not pristine",
        },
        "malonaldehyde": {
            "selected_model": malon["selection"]["selected"],
            "holdout_rms_MHz": malon["selection"]["candidates"][-1]["holdout_rms_MHz"],
            "experimental_directions": malon["selection"]["identifiability_summary"]["experimental_direction_count"],
            "predicate_regularized_directions": malon["selection"]["identifiability_summary"]["predicate_regularized_direction_count"],
            "unresolved_directions": malon["selection"]["identifiability_summary"]["unresolved_direction_count"],
        },
    }
    g36 = _g36_production_case()
    manifold = _manifold_case()
    comparison_names = (
        "rigid_LOCK_WMS_Rot_SPFIT",
        "one_and_two_internal_rotors_LOCK_XIAM_ERHAM",
        "BELGI_published_resolution_equivalence",
        "CH3SH_RAM36_published_precision_equivalence",
    )
    comparisons = {name: suite["cases"][name] for name in comparison_names}
    checks = {
        "baseline_19_of_19_retained": integrated["passed"] and len(integrated["checks"]) == 19,
        "g36_production_projection": g36["passed"],
        "multidimensional_manifold": manifold["passed"],
        "three_qm_to_fit_cases_frozen": len(qc_cases) == 3,
        "all_cross_program_cases_pass": all(item["passed"] for item in comparisons.values()),
        "ram_performance_parity": ram_perf["passed"],
        "multi_lam_parallel_parity": multi_perf["accepted"],
        "public_DME_catalog_audited": dme_audit["passed"],
        "public_DME_observations_frozen": dme_observed["passed"],
        "molecular_manifold_domain_gate": molecular_manifold["passed"],
        "predictive_uncertainty_audited": uncertainty["passed"],
    }
    return {
        "schema": "matrix.lock.reference_scope_qualification.v1",
        "checks": checks,
        "passed": all(checks.values()),
        "baseline": {
            "required_gate_count": 19,
            "artifact": integrated_path,
            "sha256": _sha256(integrated_path),
        },
        "g36_production": g36,
        "multidimensional_nonperiodic_tunneling": manifold,
        "molecular_multidimensional_tunneling": molecular_manifold,
        "qm_to_fit_validation": qc_cases,
        "cross_program_comparisons": comparisons,
        "performance": {
            "RAM36_cached_assembly_speedup": ram_perf["metrics"]["assembly_speedup"],
            "RAM36_parallel_speedup": ram_perf["metrics"]["parallel_speedup"],
            "RAM36_derivative_speedup": ram_perf["metrics"]["derivative_speedup"],
            "multi_LAM_jacobian_speedup": multi_perf["best_parallel_speedup"],
            "timing_scope": "recorded LOCK internal timings; no cross-machine speed claim against external programs",
        },
        "claim_boundaries": {
            "G36": "production symmetry projection and 6830 observed DME components are qualified; native ERHAM-level fitting remains open",
            "multidimensional_tunneling": "the numerical contract is qualified and the first molecular grid is correctly rejected as domain-unconverged",
            "QM_to_fit": "three workflows are frozen, with limitations and non-improvements retained rather than suppressed",
            "predictive_uncertainty": uncertainty["decision"],
        "performance": "speedups compare equivalent LOCK paths on the recorded host",
        "DME_data": dme_audit["scientific_boundary"],
        },
        "source_artifacts": {
            path: _sha256(path) for path in source_paths
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": report["checks"]}, indent=2))
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
