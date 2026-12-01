"""Check optimized-geometry force constants for orbital-anchored Morse coupling."""

from __future__ import annotations

import json

import numpy as np

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT
from benchmark_atomic_force_constants import MASS_AMU, _spectrum
from fit_intrabond_orbital_morse import _prepare_integral, radial_values


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
FIT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_orbital_morse_fit_20261003.json"
GEOMETRIES = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_orbital_morse_20261003.json"
PREVIOUS = ROOT / "docs/reports/localized_gfn2_lcb26_atomic_force_constants_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_orbital_morse_force_constants_20261003.json"


def _correction_derivatives(
    coordinates_bohr: np.ndarray, case: dict, coefficients: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    atoms = case["bonds"]
    delta = coordinates_bohr[atoms[:, 0]]-coordinates_bohr[atoms[:, 1]]
    distance = np.linalg.norm(delta, axis=1)
    direction = delta/distance[:, None]
    current = dict(case)
    current["distance"] = distance
    _, first, second = radial_values(current, coefficients)
    gradient = np.zeros_like(coordinates_bohr)
    hessian = np.zeros((coordinates_bohr.size, coordinates_bohr.size))
    for (left, right), unit, radius, slope, curvature in zip(
        atoms, direction, distance, first, second, strict=True,
    ):
        gradient[left] += slope*unit
        gradient[right] -= slope*unit
        projector = np.outer(unit, unit)
        block = curvature*projector+(slope/radius)*(np.eye(3)-projector)
        l = slice(3*left, 3*left+3)
        r = slice(3*right, 3*right+3)
        hessian[l, l] += block
        hessian[r, r] += block
        hessian[l, r] -= block
        hessian[r, l] -= block
    return gradient, hessian


def main() -> None:
    data = json.loads(DATA.read_text())
    fit = json.loads(FIT.read_text())
    geometries = json.loads(GEOMETRIES.read_text())
    previous = json.loads(PREVIOUS.read_text())
    geometry_by_id = {case["id"]: case for case in geometries["cases"]}
    previous_by_id = {case["id"]: case for case in previous["cases"]}
    coefficients = np.asarray(fit["coefficients"])
    cases = []
    for raw in data["cases"]:
        if raw["split"] not in {"validation", "external_validation"}:
            continue
        case = _prepare_integral(raw)
        coordinates = np.asarray(geometry_by_id[raw["id"]]["orbital_morse"][
            "optimized_coordinates_angstrom"])
        calculator = GFN2Calculator(
            raw["symbols"], charge=raw["charge"], multiplicity=raw["multiplicity"],
            temperature_kelvin=0.0, density_solver="diagonalization",
        )
        result = calculator.evaluate(
            coordinates, retain_orbitals=True,
            compute_bond_orders=False, collect_telemetry=False)
        if not result.converged or result.orbital_state is None:
            raise RuntimeError(f"GFN2 Hessian failed: {raw['id']}")
        hessian = np.array(calculator.ground_state_hessian(
            result.orbital_state).hessian_hartree_per_bohr2, copy=True)
        gradient = np.array(result.gradient_hartree_per_bohr, copy=True)
        correction_gradient, correction_hessian = _correction_derivatives(
            coordinates*ANGSTROM_TO_BOHR, case, coefficients)
        gradient += correction_gradient
        hessian += correction_hessian
        masses = np.asarray([MASS_AMU[symbol] for symbol in raw["symbols"]])
        reference_frequencies = _spectrum(
            case["reference_hessian"], np.asarray(raw["coordinates_angstrom"]), masses)
        frequencies = _spectrum(hessian, coordinates, masses)
        error = frequencies-reference_frequencies
        score = {
            "frequency_mae_cm1": float(np.mean(np.abs(error))),
            "frequency_rmse_cm1": float(np.sqrt(np.mean(error*error))),
            "imaginary_mode_count": int(np.count_nonzero(frequencies < 0)),
            "gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(gradient*gradient))),
        }
        prior = previous_by_id[raw["id"]]["scores"]
        cases.append({"id": raw["id"], "split": raw["split"],
                      "mode_count": len(frequencies),
                      "baseline": prior["baseline"],
                      "atomic_morse": prior["atomic_morse"],
                      "orbital_morse": score})
        print(raw["id"], round(score["frequency_mae_cm1"], 2), flush=True)
    report = {"schema": "matrix.localized_gfn2_lcb26_orbital_morse_force_constants.v1",
              "fit": str(FIT.relative_to(ROOT)),
              "comparison": "ascending harmonic frequency spectra at separately optimized geometries",
              "previous": str(PREVIOUS.relative_to(ROOT)), "cases": cases}
    for split in ("validation", "external_validation"):
        members = [case for case in cases if case["split"] == split]
        report[split+"_summary"] = {
            "cases": len(members), "modes": sum(case["mode_count"] for case in members),
            "mean_case_frequency_mae_cm1": {
                name: float(np.mean([case[name]["frequency_mae_cm1"] for case in members]))
                for name in ("baseline", "atomic_morse", "orbital_morse")}}
    REPORT.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({split: report[split+"_summary"]
                      for split in ("validation", "external_validation")}, indent=2))


if __name__ == "__main__":
    main()
