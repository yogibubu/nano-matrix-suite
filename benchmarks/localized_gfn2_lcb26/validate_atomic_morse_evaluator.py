"""Certify atomic-synthon fit and evaluator on stored LCB26 structures."""

from __future__ import annotations

import json

import numpy as np

from matrix_fragment_ndo.intrabond_atomic import (
    AtomicMorseIntrabondModel,
    evaluate_atomic_intrabond_correction,
)

from audit_targets import ROOT
from fit_intrabond_atomic_morse import _prepare_atomic, radial_values
from fit_local_geminal import DATA, _corrected_gradient, _corrected_hessian
from validate_optimized_geometries_atomic_morse import _channels


FIT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_atomic_morse_fit_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_atomic_morse_evaluator_certificate_20261003.json"


def main() -> None:
    data = json.loads(DATA.read_text())
    fit = json.loads(FIT.read_text())
    model = AtomicMorseIntrabondModel.from_fit_report(fit)
    energy_errors = []
    gradient_errors = []
    hessian_errors = []
    for raw in data["cases"]:
        case = _prepare_atomic(raw)
        xyz = np.asarray(raw["coordinates_angstrom"]) * 1.8897261246257702
        result = evaluate_atomic_intrabond_correction(
            xyz, _channels(raw, case), model,
            compute_hessian=case["baseline_hessian"] is not None)
        energy, first, second = radial_values(case, np.asarray(fit["coefficients"]))
        energy_errors.append(abs(result.energy_hartree-float(np.sum(energy))))
        fit_gradient = _corrected_gradient(case, first)-case["baseline_gradient"]
        gradient_errors.append(float(np.max(np.abs(result.gradient_hartree_per_bohr-fit_gradient))))
        if result.hessian_hartree_per_bohr2 is not None:
            fit_hessian = _corrected_hessian(case, first, second)-case["baseline_hessian"]
            hessian_errors.append(float(np.max(np.abs(result.hessian_hartree_per_bohr2-fit_hessian))))
    report = {
        "schema": "matrix.localized_gfn2_lcb26_atomic_morse_evaluator_certificate.v1",
        "fit": str(FIT.relative_to(ROOT)),
        "cases": len(data["cases"]), "hessian_cases": len(hessian_errors),
        "maximum_energy_difference_hartree": max(energy_errors),
        "maximum_gradient_difference_hartree_per_bohr": max(gradient_errors),
        "maximum_hessian_difference_hartree_per_bohr2": max(hessian_errors),
    }
    REPORT.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
