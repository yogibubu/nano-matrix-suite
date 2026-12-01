"""Finite-difference certificate for the true-ERI radial surrogate derivatives."""

from __future__ import annotations

import json
import sys

import numpy as np

from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT
from benchmark_true_eri_force_constants import _correction_derivatives
from fit_intrabond_true_eri import _prepare
from validate_optimized_geometries_true_eri import _correction


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
ERI_DATA = ROOT / "docs/reports/localized_gfn2_lcb26_true_bond_eri_audit_20261003.json"
EQUILIBRIA_FIT = "--equilibria-fit" in sys.argv[1:]
EQUILIBRIA_H2_FIT = "--equilibria-h2-fit" in sys.argv[1:]
FIT = ROOT / ("docs/reports/localized_gfn2_lcb26_true_eri_equilibria_h2_fit_20261003.json"
              if EQUILIBRIA_H2_FIT else
              "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_fit_20261003.json"
              if EQUILIBRIA_FIT else
              "docs/reports/localized_gfn2_lcb26_true_eri_atomic_tilt_fit_20261003.json")
REPORT = ROOT / ("docs/reports/localized_gfn2_lcb26_true_eri_equilibria_h2_derivatives_20261003.json"
                 if EQUILIBRIA_H2_FIT else
                 "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_derivatives_20261003.json"
                 if EQUILIBRIA_FIT else
                 "docs/reports/localized_gfn2_lcb26_true_eri_derivatives_20261003.json")
STEP_BOHR = 1e-5


def main():
    data = json.loads(DATA.read_text())
    eri = json.loads(ERI_DATA.read_text())
    fit = json.loads(FIT.read_text())
    eri_by_id = {case["id"]: case for case in eri["cases"]}
    parameters = np.asarray(list(fit["parameters"].values()), dtype=float)
    cases = []
    for raw in data["cases"]:
        if raw["id"] not in {"LCB26:harmonic:trans-acrolein", "LCB26:harmonic:phenol"}:
            continue
        case = _prepare(raw, eri_by_id[raw["id"]])
        coordinates = np.asarray(raw["coordinates_angstrom"]) * ANGSTROM_TO_BOHR
        gradient, hessian = _correction_derivatives(coordinates, case, parameters)
        numeric_gradient = np.empty_like(gradient)
        numeric_hessian = np.empty_like(hessian)
        for index in range(coordinates.size):
            displacement = np.zeros_like(coordinates)
            displacement.ravel()[index] = STEP_BOHR
            plus_energy, _ = _correction(case, parameters, coordinates + displacement)
            minus_energy, _ = _correction(case, parameters, coordinates - displacement)
            numeric_gradient.ravel()[index] = (
                plus_energy - minus_energy
            ) / (2 * STEP_BOHR)
            plus_gradient, _ = _correction_derivatives(
                coordinates + displacement, case, parameters
            )
            minus_gradient, _ = _correction_derivatives(
                coordinates - displacement, case, parameters
            )
            numeric_hessian[:, index] = (
                (plus_gradient - minus_gradient) / (2 * STEP_BOHR)
            ).ravel()
        cases.append({
            "id": raw["id"],
            "gradient_max_absolute_error_hartree_per_bohr": float(
                np.max(np.abs(gradient - numeric_gradient))
            ),
            "hessian_max_absolute_error_hartree_per_bohr2": float(
                np.max(np.abs(hessian - numeric_hessian))
            ),
        })
    report = {
        "schema": "matrix.localized_gfn2_true_eri_surrogate_derivatives.v1",
        "fit": str(FIT.relative_to(ROOT)),
        "finite_difference_step_bohr": STEP_BOHR,
        "scope": "local fitted radial correction only; not an analytic derivative of the recomputed GFN2 orbitals or the exact PySCF ERI",
        "cases": cases,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
