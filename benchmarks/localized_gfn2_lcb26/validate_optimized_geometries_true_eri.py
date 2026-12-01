"""Held-out geometry validation of the seven-parameter true-ERI pilot."""

from __future__ import annotations

import json
import hashlib
import sys

import numpy as np
from scipy.optimize import minimize

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT
from fit_intrabond_true_eri import _prepare
from fit_intrabond_true_eri_tilt import radial_values
from validate_optimized_geometries import _aligned_rmsd, _bond_mae


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
ERI_DATA = ROOT / "docs/reports/localized_gfn2_lcb26_true_bond_eri_audit_20261003.json"
ATOMIC_TILT = "--atomic-tilt" in sys.argv[1:]
EQUILIBRIA_FIT = "--equilibria-fit" in sys.argv[1:]
EQUILIBRIA_H2_FIT = "--equilibria-h2-fit" in sys.argv[1:]
METHOD = ("true_eri_equilibria_h2" if EQUILIBRIA_H2_FIT else
          "true_eri_equilibria" if EQUILIBRIA_FIT else
          "true_eri_atomic_tilt" if ATOMIC_TILT else "true_eri_tilt")
FIT = ROOT / ("docs/reports/localized_gfn2_lcb26_true_eri_equilibria_h2_fit_20261003.json"
              if EQUILIBRIA_H2_FIT else
              "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_fit_20261003.json"
              if EQUILIBRIA_FIT else
              "docs/reports/localized_gfn2_lcb26_true_eri_atomic_tilt_fit_20261003.json"
              if ATOMIC_TILT else "docs/reports/localized_gfn2_lcb26_true_eri_tilt_fit_20261003.json")
BASELINE = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_atomic_morse_20261003.json"
REPORT = ROOT / ("docs/reports/localized_gfn2_lcb26_optimized_validation_true_eri_equilibria_h2_20261003.json"
                 if EQUILIBRIA_H2_FIT else
                 "docs/reports/localized_gfn2_lcb26_optimized_validation_true_eri_equilibria_20261003.json"
                 if EQUILIBRIA_FIT else
                 "docs/reports/localized_gfn2_lcb26_optimized_validation_true_eri_atomic_tilt_20261003.json"
                 if ATOMIC_TILT else "docs/reports/localized_gfn2_lcb26_optimized_validation_true_eri_20261003.json")


def _correction(case, parameters, coordinates_bohr):
    delta = coordinates_bohr[case["bonds"][:, 0]] - coordinates_bohr[case["bonds"][:, 1]]
    distances = np.linalg.norm(delta, axis=1)
    current = case | {"distance": distances}
    energies, first, _ = radial_values(current, parameters)
    gradient = np.zeros_like(coordinates_bohr)
    directions = delta / distances[:, None]
    np.add.at(gradient, case["bonds"][:, 0], first[:, None] * directions)
    np.add.at(gradient, case["bonds"][:, 1], -first[:, None] * directions)
    return float(np.sum(energies)), gradient


def _optimize(raw, eri_case, parameters, *, start_coordinates_angstrom=None):
    reference = np.asarray(raw["coordinates_angstrom"], dtype=float)
    start = (reference if start_coordinates_angstrom is None else
             np.asarray(start_coordinates_angstrom, dtype=float))
    if start.shape != reference.shape or np.max(np.abs(start - reference)) > 0.2:
        raise ValueError("start geometry is outside the anchor optimization box")
    case = _prepare(raw, eri_case)
    calculator = GFN2Calculator(
        raw["symbols"], charge=raw["charge"], multiplicity=raw["multiplicity"],
        temperature_kelvin=0.0, density_solver="diagonalization",
    )

    def objective(flat):
        coordinates = flat.reshape(-1, 3)
        result = calculator.evaluate(
            coordinates, compute_bond_orders=False, collect_telemetry=False,
        )
        if not result.converged:
            raise RuntimeError(f"GFN2 geometry step failed: {raw['id']}")
        energy, gradient = _correction(case, parameters, coordinates * ANGSTROM_TO_BOHR)
        return (float(result.energy_hartree) + energy,
                (np.asarray(result.gradient_hartree_per_bohr) + gradient).ravel()
                * ANGSTROM_TO_BOHR)

    result = minimize(
        objective, start.ravel(), jac=True, method="L-BFGS-B",
        bounds=[(float(value - 0.2), float(value + 0.2)) for value in reference.ravel()],
        options={"maxiter": 300, "ftol": 1e-13, "gtol": 1e-5},
    )
    optimized = result.x.reshape(-1, 3)
    displacement = np.abs(optimized - reference)
    return {
        "converged": bool(result.success), "message": str(result.message),
        "iterations": int(result.nit), "energy_hartree": float(result.fun),
        "aligned_rmsd_angstrom": _aligned_rmsd(reference, optimized),
        "bond_mae_angstrom": _bond_mae(reference, optimized, raw["bonds"]),
        "maximum_coordinate_displacement_angstrom": float(np.max(displacement)),
        "active_coordinate_bounds": int(np.count_nonzero(displacement >= 0.2 - 1e-8)),
        "optimized_coordinates_angstrom": optimized.tolist(),
    }


def main():
    data = json.loads(DATA.read_text())
    eri = json.loads(ERI_DATA.read_text())
    fit = json.loads(FIT.read_text())
    baseline = json.loads(BASELINE.read_text())
    eri_by_id = {case["id"]: case for case in eri["cases"]}
    baseline_by_id = {case["id"]: case for case in baseline["cases"]}
    parameters = np.asarray(list(fit["parameters"].values()), dtype=float)
    cases = []
    for raw in data["cases"]:
        if raw["split"] not in {"validation", "external_validation"}:
            continue
        measured = _optimize(raw, eri_by_id[raw["id"]], parameters)
        old = baseline_by_id[raw["id"]]
        cases.append({"id": raw["id"], "split": raw["split"],
                      "bond_count": len(raw["bonds"]),
                      "baseline": old["baseline"], "v2": old["v2"],
                      "atomic_morse": old["atomic_morse"], METHOD: measured})
        print(raw["id"], measured["bond_mae_angstrom"], flush=True)
    report = {
        "schema": "matrix.localized_gfn2_optimized_validation_true_eri.v1",
        "method": METHOD,
        "fit": str(FIT.relative_to(ROOT)),
        "fit_sha256": hashlib.sha256(FIT.read_bytes()).hexdigest(),
        "eri_data": str(ERI_DATA.relative_to(ROOT)),
        "validation_warning": "These fixed cases were excluded from fitting but had been consulted during earlier model development.",
        "cases": cases,
    }
    for split in ("validation", "external_validation"):
        members = [case for case in cases if case["split"] == split]
        report[split + "_summary"] = {
            "count": len(members),
            "all_converged": all(case[METHOD]["converged"] for case in members),
            "mean_bond_mae_angstrom": {
                name: float(np.mean([case[name]["bond_mae_angstrom"] for case in members]))
                for name in ("baseline", "v2", "atomic_morse", METHOD)
            },
            "pooled_bond_mae_angstrom": {
                name: float(sum(case["bond_count"] * case[name]["bond_mae_angstrom"]
                                for case in members) / sum(case["bond_count"] for case in members))
                for name in ("baseline", "v2", "atomic_morse", METHOD)
            },
        }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({split: report[split + "_summary"]
                      for split in ("validation", "external_validation")}, indent=2))


if __name__ == "__main__":
    main()
