#!/usr/bin/env python3
"""Numerically qualify the integrated LOCK scientific-workflow additions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_gf import (
    adaptive_surface_oscillator_matrices,
    fit_adaptive_effective_surface,
)
from matrix_rovib import (
    LOCKBlockRequirement,
    ModelCandidateEvaluation,
    OperatorFamily,
    build_lock_studio_dashboard,
    build_qm_parameter_graph,
    create_staged_project,
    plan_lock_resources,
    promote_staged_project,
    record_stage_result,
    select_registered_operator_hierarchy,
)


SCHEMA = "matrix.lock.integrated_scientific_workflow_qualification.v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]

    x = np.linspace(-2.0, 2.0, 17)[:, None]
    polynomial_values = np.asarray([
        0.7 * x[:, 0] ** 2 - 0.2 * x[:, 0] ** 3 + 0.03 * x[:, 0] ** 4,
        -0.3 * x[:, 0] + 0.1 * x[:, 0] ** 4,
    ])
    polynomial = fit_adaptive_effective_surface(
        x, polynomial_values, minimum_degree=1, maximum_degree=6, tolerance=1.0e-10
    )
    polynomial_error = float(np.max(np.abs(
        polynomial.evaluate(x).T - polynomial_values
    )))

    axis = np.linspace(-1.5, 1.5, 7)
    grid = np.asarray([(a, b) for a in axis for b in axis])
    nonpolynomial_values = np.asarray([
        np.sin(1.7 * grid[:, 0]) * np.cos(1.3 * grid[:, 1])
        + 0.05 * grid[:, 0] * grid[:, 1]
    ])
    tabulated = fit_adaptive_effective_surface(
        grid, nonpolynomial_values, minimum_degree=1, maximum_degree=2,
        tolerance=1.0e-5,
    )
    tabulated_node_error = float(np.max(np.abs(
        tabulated.evaluate(grid).T - nonpolynomial_values
    )))
    oscillator = adaptive_surface_oscillator_matrices(
        tabulated, np.asarray(((0, 0), (1, 0), (0, 1), (1, 1)))
    )
    hermiticity_error = float(np.max(np.abs(
        oscillator - np.swapaxes(oscillator, 1, 2)
    )))

    project = create_staged_project(
        name="qualification", molecular_identity={"formula": "X2", "charge": 0}
    )
    state_registry = {"states": {"ground": {"symmetry": "A"}}}
    project = record_stage_result(
        project,
        stage="explore",
        artifacts={"surface_qualification": "surface.json"},
        evidence={
            "coordinate_model_selected": True,
            "symmetry_complete": True,
            "state_registry_stable": True,
            "surface_qualified": True,
            "parameter_mapping_complete": True,
        },
        state_registry=state_registry,
        parameter_registry={"parameters": {"A": {"unit": "MHz"}}},
    )
    project = promote_staged_project(project, target_stage="refine")
    project = record_stage_result(
        project,
        stage="refine",
        artifacts={"fit": "fit.json"},
        evidence={
            "fit_converged": True,
            "full_parameter_rank": True,
            "numerical_convergence": True,
            "holdout_defined": True,
            "physical_guards_passed": True,
        },
        state_registry=state_registry,
        parameter_registry={
            "parameters": {"A": {"unit": "MHz"}, "DJ": {"unit": "MHz"}}
        },
    )
    refinement_project = project
    promoted = promote_staged_project(project, target_stage="validate")

    qm_graph = build_qm_parameter_graph(
        (
            {"path": "A", "value": 10000.0, "sigma": 100.0,
             "source_quantity": "equilibrium geometry", "operator_family": "rigid"},
            {"path": "DJ", "value": 0.001, "sigma": 0.0002,
             "source_quantity": "cubic force field", "operator_family": "quartic"},
        ),
        (
            {"path": "A", "value": 9950.0, "standard_error": 0.2},
            {"path": "B", "value": 4000.0, "standard_error": 0.1},
            {"path": "DJ", "value": 0.0018, "standard_error": 0.00001},
        ),
        experimental_jacobian=np.asarray(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))),
        augmented_jacobian=np.asarray(
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 5000.0))
        ),
    )

    hierarchy = select_registered_operator_hierarchy(
        (
            ModelCandidateEvaluation(
                "rigid", ("A",), (1.0, -1.0, 0.5), np.asarray(((1.0,), (0.5,), (0.2,))),
                validation_residuals=(0.8,), prospective_residuals=(1.0,),
            ),
            ModelCandidateEvaluation(
                "rigid+quartic", ("A", "DJ"), (0.2, -0.1, 0.05),
                np.asarray(((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))),
                validation_residuals=(0.1,), prospective_residuals=(0.12,),
            ),
        ),
        (
            OperatorFamily("rigid", 2, ("A", "B", "C")),
            OperatorFamily("quartic", 4, ("D*",), prerequisites=("rigid",)),
        ),
        model_class="watson",
    )

    blocks = (
        LOCKBlockRequirement("J=2", 50, 10, factorized_term_count=8),
        LOCKBlockRequirement("J=70", 6000, 40, factorized_term_count=184),
    )
    resources = plan_lock_resources(
        blocks, memory_budget_bytes=512 * 1024**2, requested_workers=8,
        input_contract={"model": "qualification", "J_max": 70},
    )
    resources_repeat = plan_lock_resources(
        blocks, memory_budget_bytes=512 * 1024**2, requested_workers=8,
        input_contract={"model": "qualification", "J_max": 70},
    )
    dashboard = build_lock_studio_dashboard(
        refinement_project,
        qm_parameter_graph=qm_graph,
        model_selection=hierarchy,
        resource_plan=resources,
        surface_qualification=tabulated.to_dict(),
    )

    production = _read(root / "docs/reports/lock_production_engine_qualification_20261017.json")
    qm_case = _read(root / "docs/reports/lock_qm_seeded_refinement_20261015.json")
    fad = _read(
        root / "benchmarks/pdvci/molecular/formic_acid_dimer/results/curvilinear_b3lyp/"
        "corrected_b3lyp_nmode_vscf_d6_201.json"
    )
    fad_nmode = fad["nmode_calculation"]
    checks = {
        "adaptive_polynomial_qualified": polynomial.qualified,
        "adaptive_polynomial_error_below_1e-10": polynomial_error <= 1.0e-10,
        "nonpolynomial_falls_back_to_tabulated": tabulated.representation == "tabulated-linear",
        "tabulated_nodes_reproduced": tabulated_node_error <= 1.0e-12,
        "tabulated_oscillator_projection_hermitian": hermiticity_error <= 1.0e-12,
        "stage_promoted_to_validation": promoted["current_stage"] == "validate",
        "parameter_registry_extended_without_relabeling": (
            promoted["stages"][-1]["parameter_registry"]["parameters"]["A"]["unit"] == "MHz"
        ),
        "qm_graph_complete": qm_graph["complete"],
        "qm_predicates_raise_rank": qm_graph["rank_gain_from_qm"] == 1,
        "large_qm_shift_flagged": any(
            item["large_qm_shift"] for item in qm_graph["parameters"]
        ),
        "registered_hierarchy_selects_quartic": hierarchy["selected"] == "rigid+quartic",
        "resource_plan_ready": resources["ready"],
        "resource_plan_selects_dense_and_matrix_free": (
            {item["backend"] for item in resources["blocks"]} == {"dense", "matrix-free"}
        ),
        "resource_plan_deterministic": resources == resources_repeat,
        "studio_uses_same_promotion_gates": dashboard["ready_for_next_stage"],
        "existing_production_engine_qualified": bool(production["passed"]),
        "existing_qm_seeded_real_case_qualified": bool(qm_case["acceptance"]["passed"]),
        "fad_vscf_projection_within_declared_tolerance": (
            fad_nmode["pair_contraction_maximum_fit_error_cm-1"]
            <= fad_nmode["pair_contraction_fit_tolerance_cm-1"]
        ),
        "fad_eigensolver_residual_below_1e-6_cm-1": (
            fad_nmode["maximum_eigen_residual_cm-1"] <= 1.0e-6
        ),
    }
    payload = {
        "schema": SCHEMA,
        "checks": checks,
        "passed": all(checks.values()),
        "adaptive_surface": {
            "polynomial_degree": polynomial.degree,
            "polynomial_maximum_error": polynomial_error,
            "fallback_representation": tabulated.representation,
            "tabulated_node_error": tabulated_node_error,
            "oscillator_hermiticity_error": hermiticity_error,
        },
        "staged_workflow": {
            "final_stage": promoted["current_stage"],
            "promotion_count": len(promoted["promotions"]),
            "parameter_count_after_refinement": len(
                promoted["stages"][-1]["parameter_registry"]["parameters"]
            ),
        },
        "qm_parameter_graph": {
            "experimental_rank": qm_graph["experimental_identifiability"]["rank"],
            "augmented_rank": qm_graph["augmented_identifiability"]["rank"],
            "rank_gain": qm_graph["rank_gain_from_qm"],
            "large_shift_count": sum(
                item["large_qm_shift"] for item in qm_graph["parameters"]
            ),
        },
        "model_selection": {
            "selected": hierarchy["selected"],
            "reason": hierarchy["reason"],
        },
        "resource_plan": resources,
        "studio": {
            "stage": dashboard["stage"],
            "ready_for_next_stage": dashboard["ready_for_next_stage"],
            "attention_count": len(dashboard["attention"]),
        },
        "existing_real_cases": {
            "compiled_kernel_speedup": production["operator_profile"]["kernels"]
                ["compiled_factorized"]["speedup"],
            "production_cross_program_cases": production["cross_program_case_count"],
            "production_real_cases": production["real_case_count"],
            "qm_seeded_2mf_passed": qm_case["acceptance"]["passed"],
            "fad_vscf_effective_fit_error_cm-1": (
                fad_nmode["pair_contraction_maximum_fit_error_cm-1"]
            ),
            "fad_vscf_effective_fit_tolerance_cm-1": (
                fad_nmode["pair_contraction_fit_tolerance_cm-1"]
            ),
            "fad_eigen_residual_cm-1": fad_nmode["maximum_eigen_residual_cm-1"],
            "fad_matrix_dimension": fad_nmode["matrix_dimension"],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not payload["passed"]:
        raise SystemExit("LOCK integrated scientific-workflow qualification failed")


def _read(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


if __name__ == "__main__":
    main()
