#!/usr/bin/env python3
"""Aggregate every autonomous MATRIX-GFN2 scientific workflow gate."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path


REQUIRED_REGIMES = {
    "charged",
    "open-shell",
    "transition-metal",
    "noncovalent",
    "multipole",
    "dispersion",
}


def _read(root: Path, name: str) -> dict[str, object]:
    return json.loads((root / name).read_text(encoding="utf-8"))


def run(root: Path) -> dict[str, object]:
    corpus = _read(root, "reference_corpus.json")
    parity = _read(root, "matrix_xtb_oracle_report.json")
    workflow = _read(root, "matrix_workflow_qualification_report.json")
    embedding = _read(root, "matrix_point_charge_report.json")
    cm5 = _read(root, "matrix_cm5_report.json")
    hybrid = _read(root, "matrix_hybrid_solver_report.json")
    regimes = sorted(
        {purpose for case in corpus["cases"] for purpose in case["purpose"]}
    )
    cm5_cases = {case["case_id"] for case in cm5["cases"]}
    workflow_cases = workflow["cases"]
    gates = {
        "eighteen_case_energy_gradient_property_parity": (
            parity["production_parity"]
            and parity["passed_cases"] == parity["total_cases"] == 18
        ),
        "optimization_convergence": all(
            case["optimization"]["converged"] for case in workflow_cases
        ),
        "optimization_monotonic_trajectories": all(
            case["optimization"]["monotonic_energy"] for case in workflow_cases
        ),
        "optimization_trajectory_parity": workflow["optimizer_trajectory_parity"],
        "vibrational_hessian_frequency_parity": workflow["vibrational_parity"],
        "charged_state_coverage": "charged" in regimes and "ammonium" in cm5_cases,
        "open_shell_coverage": (
            "open-shell" in regimes and "hydroxyl_radical" in cm5_cases
        ),
        "transition_metal_coverage": (
            "transition-metal" in regimes and "iron_oxide" in cm5_cases
        ),
        "whole_molecule_cm5": cm5["passed"],
        "point_charge_embedding_energy_forces": embedding["passed"],
        "embedding_action_reaction": (
            embedding["errors"]["total_translation_gradient_hartree_per_bohr"]
            <= embedding["acceptance"]["total_translation_gradient_hartree_per_bohr"]
        ),
        "open_shell_solver_fallback": (
            hybrid["open_shell_fallback_solver"] == "diagonalization"
        ),
    }
    return {
        "schema": "matrix.gfn2.end-to-end-qualification.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "autonomous_runtime": True,
        "external_runtime_used": False,
        "scientific_regimes": regimes,
        "workflow_case_ids": [case["case_id"] for case in workflow_cases],
        "cm5_case_ids": sorted(cm5_cases),
        "gates": gates,
        "passed": all(gates.values()) and REQUIRED_REGIMES <= set(regimes),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
