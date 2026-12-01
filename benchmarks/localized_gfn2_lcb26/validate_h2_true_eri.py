"""Out-of-fit H2 equilibrium check for the true-ERI atomic-tilt pilot."""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT


ERI_DATA = ROOT / "docs/reports/localized_gfn2_lcb26_true_bond_eri_audit_20261003.json"
EQUILIBRIA_FIT = "--equilibria-fit" in sys.argv[1:]
EQUILIBRIA_H2_FIT = "--equilibria-h2-fit" in sys.argv[1:]
FIT = ROOT / ("docs/reports/localized_gfn2_lcb26_true_eri_equilibria_h2_fit_20261003.json"
              if EQUILIBRIA_H2_FIT else
              "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_fit_20261003.json"
              if EQUILIBRIA_FIT else
              "docs/reports/localized_gfn2_lcb26_true_eri_atomic_tilt_fit_20261003.json")
REPORT = ROOT / ("docs/reports/localized_gfn2_lcb26_true_eri_equilibria_h2_anchor_check_20261003.json"
                 if EQUILIBRIA_H2_FIT else
                 "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_h2_check_20261003.json"
                 if EQUILIBRIA_FIT else
                 "docs/reports/localized_gfn2_lcb26_true_eri_h2_check_20261003.json")


def main():
    audit = json.loads(ERI_DATA.read_text())
    fit = json.loads(FIT.read_text())
    bond = next(case["bonds"][0] for case in audit["cases"]
                if case["id"] == "synthetic:H2:0.74angstrom")
    parameters = fit["parameters"]
    k = bond["eri_ia_ia_hartree"]
    kp = bond["frozen_eri_radial_derivative_hartree_per_bohr"]
    kpp = bond["frozen_eri_radial_curvature_hartree_per_bohr2"]
    gap = bond["local_gap_hartree"]
    a = 2 * (kp / k + parameters["radial_tilt_H_per_bohr"]) + 1.2
    b = kpp / k - (kp / k) ** 2 + parameters["log_curvature_shift_per_bohr2"]
    calculator = GFN2Calculator(
        ["H", "H"], temperature_kelvin=0.0, density_solver="diagonalization"
    )

    def energies(distance_angstrom):
        result = calculator.evaluate(
            np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, distance_angstrom]]),
            compute_bond_orders=False, collect_telemetry=False,
        )
        if not result.converged:
            raise RuntimeError("H2 GFN2 did not converge")
        x = distance_angstrom * ANGSTROM_TO_BOHR - bond["distance_bohr"]
        correction = (-0.5 * parameters["scale_H"] * k * k / gap
                      * np.exp(a * x + b * x * x))
        return float(result.energy_hartree), float(result.energy_hartree + correction)

    baseline = minimize_scalar(lambda r: energies(r)[0], bounds=(0.5, 1.2), method="bounded")
    corrected = minimize_scalar(lambda r: energies(r)[1], bounds=(0.5, 1.2), method="bounded")
    if not baseline.success or not corrected.success:
        raise RuntimeError("H2 scalar optimization failed")
    report = {
        "schema": "matrix.localized_gfn2_true_eri_h2_check.v1",
        "eri_data": str(ERI_DATA.relative_to(ROOT)),
        "fit": str(FIT.relative_to(ROOT)),
        "scan_bounds_angstrom": [0.5, 1.2],
        "gfn2_equilibrium_angstrom": float(baseline.x),
        "corrected_equilibrium_angstrom": float(corrected.x),
        "shift_angstrom": float(corrected.x - baseline.x),
        "limitation": (
            "H2 is an explicit geometry training target; this confirms optimization reproducibility, not independent transfer."
            if EQUILIBRIA_H2_FIT else
            "Out-of-fit internal check, not a reference-accuracy claim; correction uses fixed H2 anchor near 0.74 angstrom."
        ),
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
