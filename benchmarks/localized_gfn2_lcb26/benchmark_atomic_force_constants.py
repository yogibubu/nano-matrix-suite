"""Compare optimized-geometry harmonic spectra to an a posteriori length fix."""

from __future__ import annotations

import json

import numpy as np

from matrix_fragment_ndo.intrabond_atomic import (
    AtomicIntrabondModel,
    AtomicMorseIntrabondModel,
    evaluate_atomic_intrabond_correction,
)
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.workflows import harmonic_analysis

from audit_targets import ROOT
from fit_intrabond_atomic_synthons import _prepare_atomic
from validate_optimized_geometries_atomic import _channels


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
GAUSSIAN_FIT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_atomic_fit_20261003.json"
MORSE_FIT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_atomic_morse_fit_20261003.json"
GAUSSIAN_GEOMETRIES = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_atomic_20261003.json"
MORSE_GEOMETRIES = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_atomic_morse_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_atomic_force_constants_20261003.json"
MASS_AMU = {"H": 1.00784, "C": 12.011, "N": 14.007, "O": 15.999}


def _spectrum(hessian: np.ndarray, coordinates: np.ndarray, masses: np.ndarray) -> np.ndarray:
    frequencies = harmonic_analysis(hessian, coordinates, masses).frequencies_cm1
    return np.sort(frequencies)


def _assess(
    raw: dict, coordinates: np.ndarray, reference_frequencies: np.ndarray,
    channels: tuple, model: AtomicIntrabondModel | AtomicMorseIntrabondModel | None,
) -> dict:
    calculator = GFN2Calculator(
        raw["symbols"], charge=raw["charge"], multiplicity=raw["multiplicity"],
        temperature_kelvin=0.0, density_solver="diagonalization",
    )
    result = calculator.evaluate(
        coordinates, retain_orbitals=True,
        compute_bond_orders=False, collect_telemetry=False,
    )
    if not result.converged or result.orbital_state is None:
        raise RuntimeError(f"GFN2 optimized-geometry Hessian failed: {raw['id']}")
    hessian = np.array(calculator.ground_state_hessian(
        result.orbital_state).hessian_hartree_per_bohr2, dtype=float, copy=True)
    gradient = np.array(result.gradient_hartree_per_bohr, dtype=float, copy=True)
    if model is not None:
        correction = evaluate_atomic_intrabond_correction(
            coordinates*ANGSTROM_TO_BOHR, channels, model, compute_hessian=True)
        hessian += correction.hessian_hartree_per_bohr2
        gradient += correction.gradient_hartree_per_bohr
    masses = np.asarray([MASS_AMU[symbol] for symbol in raw["symbols"]])
    frequencies = _spectrum(hessian, coordinates, masses)
    difference = frequencies-reference_frequencies
    return {
        "frequency_mae_cm1": float(np.mean(np.abs(difference))),
        "frequency_rmse_cm1": float(np.sqrt(np.mean(difference**2))),
        "frequency_max_abs_error_cm1": float(np.max(np.abs(difference))),
        "imaginary_mode_count": int(np.count_nonzero(frequencies < 0)),
        "gradient_rms_hartree_per_bohr": float(np.sqrt(np.mean(gradient**2))),
        "gradient_max_abs_hartree_per_bohr": float(np.max(np.abs(gradient))),
    }


def main() -> None:
    data = json.loads(DATA.read_text())
    gaussian_report = json.loads(GAUSSIAN_GEOMETRIES.read_text())
    morse_report = json.loads(MORSE_GEOMETRIES.read_text())
    gaussian_cases = {case["id"]: case for case in gaussian_report["cases"]}
    morse_cases = {case["id"]: case for case in morse_report["cases"]}
    gaussian_model = AtomicIntrabondModel.from_fit_report(json.loads(GAUSSIAN_FIT.read_text()))
    morse_model = AtomicMorseIntrabondModel.from_fit_report(json.loads(MORSE_FIT.read_text()))
    cases = []
    for raw in data["cases"]:
        if raw["split"] not in {"validation", "external_validation"}:
            continue
        case = _prepare_atomic(raw)
        channels = _channels(raw, case)
        masses = np.asarray([MASS_AMU[symbol] for symbol in raw["symbols"]])
        reference_coordinates = np.asarray(raw["coordinates_angstrom"])
        reference_frequencies = _spectrum(
            case["reference_hessian"], reference_coordinates, masses)
        variants = (
            ("baseline", gaussian_cases[raw["id"]]["baseline"], None),
            ("atomic_gaussian", gaussian_cases[raw["id"]]["atomic"], gaussian_model),
            ("atomic_morse", morse_cases[raw["id"]]["atomic_morse"], morse_model),
        )
        scores = {}
        for name, geometry, model in variants:
            if not geometry["converged"]:
                raise RuntimeError(f"unconverged optimized geometry: {raw['id']}, {name}")
            coordinates = np.asarray(geometry["optimized_coordinates_angstrom"])
            scores[name] = _assess(raw, coordinates, reference_frequencies, channels, model)
        cases.append({"id": raw["id"], "split": raw["split"],
                      "mode_count": len(reference_frequencies), "scores": scores})
        print(raw["id"], {name: round(score["frequency_mae_cm1"], 2)
                          for name, score in scores.items()}, flush=True)
    report = {
        "schema": "matrix.localized_gfn2_lcb26_atomic_force_constants.v1",
        "data": str(DATA.relative_to(ROOT)),
        "gaussian_fit": str(GAUSSIAN_FIT.relative_to(ROOT)),
        "morse_fit": str(MORSE_FIT.relative_to(ROOT)),
        "comparison": "Harmonic frequency spectra at separately optimized geometries, compared to MP2 reference",
        "frequency_pairing": "ascending signed frequency; spectrum-level error, no individual mode assignment",
        "a_posteriori_length_baseline": "Changing only reported bond lengths leaves the baseline GFN2 Hessian and its frequencies unchanged",
        "masses_amu": MASS_AMU,
        "cases": cases,
    }
    for split in ("validation", "external_validation"):
        members = [case for case in cases if case["split"] == split]
        report[split+"_summary"] = {
            "cases": len(members), "modes": sum(case["mode_count"] for case in members),
            "mean_case_frequency_mae_cm1": {
                name: float(np.mean([
                    case["scores"][name]["frequency_mae_cm1"] for case in members]))
                for name in ("baseline", "atomic_gaussian", "atomic_morse")},
            "maximum_gradient_rms_hartree_per_bohr": {
                name: float(np.max([
                    case["scores"][name]["gradient_rms_hartree_per_bohr"]
                    for case in members]))
                for name in ("baseline", "atomic_gaussian", "atomic_morse")},
        }
    REPORT.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({split: report[split+"_summary"]
                      for split in ("validation", "external_validation")}, indent=2))


if __name__ == "__main__":
    main()
