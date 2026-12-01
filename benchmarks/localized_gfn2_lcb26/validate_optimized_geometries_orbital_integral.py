"""Optimize held-out geometries with the GFN2 transition-charge coupling."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import minimize

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT
from fit_intrabond_orbital_integral import _prepare_integral, radial_values
from validate_optimized_geometries import _aligned_rmsd, _bond_mae


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
FIT = ROOT / "docs/reports/localized_gfn2_lcb26_orbital_integral_fit_20261003.json"
PREVIOUS = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_v3_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_orbital_integral_20261003.json"


def _correction(
    coordinates_bohr: np.ndarray, case: dict, coefficients: np.ndarray,
) -> tuple[float, np.ndarray]:
    atoms = case["bonds"]
    delta = coordinates_bohr[atoms[:, 0]]-coordinates_bohr[atoms[:, 1]]
    distance = np.linalg.norm(delta, axis=1)
    if np.any(distance <= 0):
        raise ValueError("coincident bonded atoms")
    current = dict(case)
    current["distance"] = distance
    energy, first, _ = radial_values(current, coefficients)
    direction = delta/distance[:, None]
    gradient = np.zeros_like(coordinates_bohr)
    np.add.at(gradient, atoms[:, 0], first[:, None]*direction)
    np.add.at(gradient, atoms[:, 1], -first[:, None]*direction)
    return float(np.sum(energy)), gradient


def _optimize(raw: dict, coefficients: np.ndarray) -> dict:
    reference = np.asarray(raw["coordinates_angstrom"], dtype=float)
    case = _prepare_integral(raw)
    calculator = GFN2Calculator(
        raw["symbols"], charge=raw["charge"], multiplicity=raw["multiplicity"],
        temperature_kelvin=0.0, density_solver="diagonalization",
    )

    def objective(flat_coordinates: np.ndarray) -> tuple[float, np.ndarray]:
        coordinates = flat_coordinates.reshape(-1, 3)
        result = calculator.evaluate(
            coordinates, compute_bond_orders=False, collect_telemetry=False)
        if not result.converged:
            raise RuntimeError(f"GFN2 geometry step failed: {raw['id']}")
        correction_energy, correction_gradient = _correction(
            coordinates*ANGSTROM_TO_BOHR, case, coefficients)
        energy = float(result.energy_hartree)+correction_energy
        gradient = (np.asarray(result.gradient_hartree_per_bohr)
                    + correction_gradient)
        return energy, (gradient*ANGSTROM_TO_BOHR).ravel()

    result = minimize(
        objective, reference.ravel(), jac=True, method="L-BFGS-B",
        bounds=[(float(value-0.2), float(value+0.2)) for value in reference.ravel()],
        options={"maxiter": 300, "ftol": 1e-13, "gtol": 1e-5},
    )
    optimized = result.x.reshape(-1, 3)
    displacement = np.abs(optimized-reference)
    return {"converged": bool(result.success), "message": str(result.message),
            "iterations": int(result.nit), "energy_hartree": float(result.fun),
            "aligned_rmsd_angstrom": _aligned_rmsd(reference, optimized),
            "bond_mae_angstrom": _bond_mae(reference, optimized, raw["bonds"]),
            "maximum_coordinate_displacement_angstrom": float(np.max(displacement)),
            "active_coordinate_bounds": int(np.count_nonzero(displacement >= 0.2-1e-8)),
            "optimized_coordinates_angstrom": optimized.tolist()}


def main() -> None:
    data = json.loads(DATA.read_text())
    fit = json.loads(FIT.read_text())
    old = json.loads(PREVIOUS.read_text())
    old_by_id = {case["id"]: case for case in old["cases"]}
    coefficients = np.asarray(fit["coefficients"])
    cases = []
    for raw in data["cases"]:
        if raw["split"] not in {"validation", "external_validation"}:
            continue
        new = _optimize(raw, coefficients)
        prior = old_by_id[raw["id"]]
        cases.append({"id": raw["id"], "split": raw["split"],
                      "baseline": prior["baseline"], "v2": prior["v2"],
                      "orbital_integral": new})
        print(raw["id"], prior["baseline"]["bond_mae_angstrom"],
              new["bond_mae_angstrom"], flush=True)
    report = {"schema": "matrix.localized_gfn2_lcb26_optimized_validation.orbital_integral.v1",
              "fit": str(FIT.relative_to(ROOT)), "cases": cases}
    for split in ("validation", "external_validation"):
        members = [case for case in cases if case["split"] == split]
        report[split+"_summary"] = {
            "count": len(members),
            "all_converged": all(case["orbital_integral"]["converged"] for case in members),
            "mean_bond_mae_angstrom": {
                name: float(np.mean([case[name]["bond_mae_angstrom"] for case in members]))
                for name in ("baseline", "v2", "orbital_integral")}}
    REPORT.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({split: report[split+"_summary"]
                      for split in ("validation", "external_validation")}, indent=2))


if __name__ == "__main__":
    main()
