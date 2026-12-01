"""Optimize held-out geometries using the atomic-synthon intrabond model."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import minimize

from matrix_fragment_ndo.intrabond_atomic import (
    AtomicBondChannel,
    AtomicMorseIntrabondModel,
    evaluate_atomic_intrabond_correction,
)
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT
from fit_intrabond_atomic_morse import _prepare_atomic
from validate_optimized_geometries import _aligned_rmsd, _bond_mae


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
FIT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_atomic_morse_fit_20261003.json"
PREVIOUS = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_v3_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_atomic_morse_20261003.json"


def _channels(raw: dict, case: dict) -> tuple[AtomicBondChannel, ...]:
    channels = []
    for index, bond in enumerate(raw["bonds"]):
        left, right = bond["atoms_zero_based"]
        synthon_a = raw["atomic_synthons"][left]
        synthon_b = raw["atomic_synthons"][right]
        channels.append(AtomicBondChannel(
            left, right, raw["symbols"][left], raw["symbols"][right],
            abs(synthon_a["charge"]), abs(synthon_b["charge"]),
            synthon_a["delocalization"], synthon_b["delocalization"],
            bond["pauling_order"], bond["distance_bohr"],
            bond["local_gap_hartree"], case["center"][index],
        ))
    return tuple(channels)


def _optimize(raw: dict, model: AtomicMorseIntrabondModel) -> dict:
    atoms = tuple(raw["symbols"])
    reference = np.asarray(raw["coordinates_angstrom"], dtype=float)
    case = _prepare_atomic(raw)
    channels = _channels(raw, case)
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
            raise RuntimeError(f"GFN2 geometry step failed: {raw['id']}")
        correction = evaluate_atomic_intrabond_correction(
            coordinates * ANGSTROM_TO_BOHR, channels, model,
        )
        energy = float(result.energy_hartree) + correction.energy_hartree
        gradient = (np.asarray(result.gradient_hartree_per_bohr, dtype=float)
                    + correction.gradient_hartree_per_bohr)
        return energy, (gradient * ANGSTROM_TO_BOHR).ravel()

    result = minimize(
        objective, reference.ravel(), jac=True, method="L-BFGS-B",
        bounds=[(float(value-0.2), float(value+0.2)) for value in reference.ravel()],
        options={"maxiter": 300, "ftol": 1e-13, "gtol": 1e-5},
    )
    optimized = result.x.reshape(-1, 3)
    displacement = np.abs(optimized-reference)
    return {
        "converged": bool(result.success), "message": str(result.message),
        "iterations": int(result.nit), "energy_hartree": float(result.fun),
        "aligned_rmsd_angstrom": _aligned_rmsd(reference, optimized),
        "bond_mae_angstrom": _bond_mae(reference, optimized, raw["bonds"]),
        "maximum_coordinate_displacement_angstrom": float(np.max(displacement)),
        "active_coordinate_bounds": int(np.count_nonzero(displacement >= 0.2-1e-8)),
        "optimized_coordinates_angstrom": optimized.tolist(),
    }


def main() -> None:
    data = json.loads(DATA.read_text())
    fit = json.loads(FIT.read_text())
    previous = json.loads(PREVIOUS.read_text())
    old_by_id = {case["id"]: case for case in previous["cases"]}
    model = AtomicMorseIntrabondModel.from_fit_report(fit)
    cases = []
    for raw in data["cases"]:
        if raw["split"] not in {"validation", "external_validation"}:
            continue
        new = _optimize(raw, model)
        old = old_by_id[raw["id"]]
        cases.append({"id": raw["id"], "split": raw["split"],
                      "baseline": old["baseline"], "v2": old["v2"], "atomic_morse": new})
        print(raw["id"], old["baseline"]["bond_mae_angstrom"],
              old["v2"]["bond_mae_angstrom"], new["bond_mae_angstrom"], flush=True)
    report = {"schema": "matrix.localized_gfn2_lcb26_optimized_validation.atomic_morse.v1",
              "fit": str(FIT.relative_to(ROOT)), "cases": cases}
    for split in ("validation", "external_validation"):
        members = [case for case in cases if case["split"] == split]
        report[split+"_summary"] = {
            "count": len(members),
            "all_converged": all(case["atomic_morse"]["converged"] for case in members),
            "mean_bond_mae_angstrom": {
                name: float(np.mean([case[name]["bond_mae_angstrom"] for case in members]))
                for name in ("baseline", "v2", "atomic_morse")},
        }
    REPORT.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({split: report[split+"_summary"]
                      for split in ("validation", "external_validation")}, indent=2))


if __name__ == "__main__":
    main()
