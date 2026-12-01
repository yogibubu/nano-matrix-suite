"""Optimize held-out H/C/N/O LCB26 molecules with the frozen local fit."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import minimize

from matrix_fragment_ndo import (
    IntrabondChannel,
    IntrabondGeminalModel,
    evaluate_intrabond_correction,
)
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
FIT = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_20261003.json"


def _aligned_rmsd(reference: np.ndarray, predicted: np.ndarray) -> float:
    first = reference - np.mean(reference, axis=0)
    second = predicted - np.mean(predicted, axis=0)
    left, _, right = np.linalg.svd(second.T @ first)
    sign = np.linalg.det(left @ right)
    rotation = left @ np.diag((1.0, 1.0, sign)) @ right
    return float(np.sqrt(np.mean(np.sum((second @ rotation - first) ** 2, axis=1))))


def _bond_mae(reference: np.ndarray, predicted: np.ndarray, bonds: list[dict]) -> float:
    values = []
    for bond in bonds:
        a, b = bond["atoms_zero_based"]
        values.append(abs(np.linalg.norm(reference[a] - reference[b])
                          - np.linalg.norm(predicted[a] - predicted[b])))
    return float(np.mean(values)) if values else 0.0


def _optimize(raw: dict, model: IntrabondGeminalModel, corrected: bool) -> dict:
    atoms = tuple(raw["symbols"])
    reference = np.asarray(raw["coordinates_angstrom"], dtype=float)
    channels = tuple(
        IntrabondChannel(*bond["atoms_zero_based"], bond["class"])
        for bond in raw["bonds"]
    )
    calculator = GFN2Calculator(
        atoms, charge=raw["charge"], multiplicity=raw["multiplicity"],
        temperature_kelvin=0.0, density_solver="diagonalization",
    )

    def objective(flat_coordinates: np.ndarray) -> tuple[float, np.ndarray]:
        coordinates = flat_coordinates.reshape(-1, 3)
        result = calculator.evaluate(
            coordinates, compute_bond_orders=False, collect_telemetry=False,
        )
        if not result.converged:
            raise RuntimeError(f"GFN2 geometry step failed to converge: {raw['id']}")
        energy = float(result.energy_hartree)
        gradient = np.asarray(result.gradient_hartree_per_bohr, dtype=float).copy()
        if corrected:
            local = evaluate_intrabond_correction(
                coordinates * ANGSTROM_TO_BOHR, channels, model
            )
            energy += local.energy_hartree
            gradient += local.gradient_hartree_per_bohr
        return energy, (gradient * ANGSTROM_TO_BOHR).ravel()

    result = minimize(
        objective, reference.ravel(), jac=True, method="L-BFGS-B",
        bounds=[(float(value - 0.2), float(value + 0.2)) for value in reference.ravel()],
        options={"maxiter": 300, "ftol": 1.0e-13, "gtol": 1.0e-5},
    )
    optimized = result.x.reshape(-1, 3)
    displacement = np.abs(optimized - reference)
    return {
        "converged": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "energy_hartree": float(result.fun),
        "aligned_rmsd_angstrom": _aligned_rmsd(reference, optimized),
        "bond_mae_angstrom": _bond_mae(reference, optimized, raw["bonds"]),
        "maximum_coordinate_displacement_angstrom": float(np.max(displacement)),
        "active_coordinate_bounds": int(np.count_nonzero(displacement >= 0.2 - 1.0e-8)),
        "optimized_coordinates_angstrom": optimized.tolist(),
    }


def main() -> None:
    data = json.loads(DATA.read_text())
    fit = json.loads(FIT.read_text())
    model = IntrabondGeminalModel.from_fit_report(fit)
    cases = []
    for raw in data["cases"]:
        if raw["split"] not in {"validation", "external_validation"}:
            continue
        baseline = _optimize(raw, model, corrected=False)
        corrected = _optimize(raw, model, corrected=True)
        cases.append({
            "id": raw["id"], "split": raw["split"],
            "baseline": baseline, "corrected": corrected,
        })
        print(raw["id"], baseline["bond_mae_angstrom"],
              corrected["bond_mae_angstrom"], flush=True)
    output = {
        "schema": "matrix.localized_gfn2_lcb26_optimized_validation.v1",
        "frozen_fit": str(FIT.relative_to(ROOT)),
        "starting_geometry": "LCB26 MP2/def2-TZVP optimized geometry",
        "local_optimization_coordinate_bounds_angstrom": 0.2,
        "cases": cases,
    }
    for split in ("validation", "external_validation"):
        members = [case for case in cases if case["split"] == split]
        output[split + "_summary"] = {
            "count": len(members),
            "all_converged": all(
                case["baseline"]["converged"] and case["corrected"]["converged"]
                for case in members
            ),
            "mean_bond_mae_before_angstrom": float(np.mean([
                case["baseline"]["bond_mae_angstrom"] for case in members
            ])),
            "mean_bond_mae_after_angstrom": float(np.mean([
                case["corrected"]["bond_mae_angstrom"] for case in members
            ])),
            "mean_aligned_rmsd_before_angstrom": float(np.mean([
                case["baseline"]["aligned_rmsd_angstrom"] for case in members
            ])),
            "mean_aligned_rmsd_after_angstrom": float(np.mean([
                case["corrected"]["aligned_rmsd_angstrom"] for case in members
            ])),
        }
    REPORT.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({
        "validation": output["validation_summary"],
        "external_validation": output["external_validation_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
