"""Seven-parameter true-ERI-anchored intrabond radial experiment."""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import least_squares

from audit_targets import ROOT
from fit_intrabond_synthon_continuous import (
    CURVATURE_SCALE,
    GRADIENT_SCALE,
    HARMONIC_CURVATURE_WEIGHT,
    INDEXED_WEIGHT,
)
from fit_intrabond_true_eri import DATA, ERI_DATA, _prepare, _score
from fit_local_geminal import _corrected_gradient, _corrected_hessian, _stretch_residuals


REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_tilt_fit_20261003.json"
ATOMIC_REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_atomic_tilt_fit_20261003.json"
NAMES = ("scale_H", "scale_C", "scale_N", "scale_O",
         "radial_tilt_H_per_bohr", "radial_tilt_heavy_per_bohr",
         "log_curvature_shift_per_bohr2")
ATOMIC_NAMES = ("scale_H", "scale_C", "scale_N", "scale_O",
                "radial_tilt_H_per_bohr", "radial_tilt_C_per_bohr",
                "radial_tilt_N_per_bohr", "radial_tilt_O_per_bohr",
                "log_curvature_shift_per_bohr2")
GAP_SLOPE = -1.2


def radial_values(case: dict, parameters: np.ndarray):
    scales = parameters[:4]
    atom_tilt = (parameters[4:8] if len(parameters) == 9
                 else np.r_[parameters[4], np.full(3, parameters[5])])
    tilt = 0.5 * (
        atom_tilt[case["left_element"]] + atom_tilt[case["right_element"]]
    )
    bond_scale = np.sqrt(
        scales[case["left_element"]] * scales[case["right_element"]]
    )
    x = case["distance"] - case["reference_distance"]
    a = 2 * (case["eri_log_slope"] + tilt) - GAP_SLOPE
    b = case["eri_log_curvature"] + parameters[-1]
    energy = (-0.5 * bond_scale * case["eri"] ** 2 / case["gap"]
              * np.exp(a * x + b * x * x))
    log_first = a + 2 * b * x
    return energy, energy * log_first, energy * (log_first * log_first + 2 * b)


def main(*, atomic_tilt: bool = False) -> None:
    data = json.loads(DATA.read_text())
    measurements = json.loads(ERI_DATA.read_text())
    eri_by_id = {case["id"]: case for case in measurements["cases"]}
    cases = [_prepare(raw, eri_by_id[raw["id"]]) for raw in data["cases"]
             if raw["id"] in eri_by_id]
    train = [case for case in cases if case["split"] == "train"]
    indexed = [case for case in cases if case["split"] == "train_geometry"]

    def residual(parameters):
        values = []
        for case in train:
            _, first, second = radial_values(case, parameters)
            gradient = _corrected_gradient(case, first)
            stretch = _stretch_residuals(
                case, _corrected_hessian(case, first, second)
            )
            values.append(gradient.ravel() / (
                GRADIENT_SCALE * np.sqrt(len(train) * gradient.size)
            ))
            values.append(np.sqrt(HARMONIC_CURVATURE_WEIGHT) * stretch / (
                CURVATURE_SCALE * np.sqrt(len(train) * max(len(stretch), 1))
            ))
        for case in indexed:
            _, first, _ = radial_values(case, parameters)
            gradient = _corrected_gradient(case, first)
            values.append(np.sqrt(INDEXED_WEIGHT) * gradient.ravel() / (
                GRADIENT_SCALE * np.sqrt(len(indexed) * gradient.size)
            ))
        values.append(0.03 * parameters[:4])
        values.append(0.03 * parameters[4:])
        return np.concatenate(values)

    count_tilts = 4 if atomic_tilt else 2
    names = ATOMIC_NAMES if atomic_tilt else NAMES
    report_path = ATOMIC_REPORT if atomic_tilt else REPORT
    initial = np.r_[np.full(4, 0.1), np.full(count_tilts, -0.5), 0.0]
    lower = np.r_[np.zeros(4), np.full(count_tilts, -2.0), -3.0]
    upper = np.r_[np.full(4, 2.0), np.full(count_tilts, 2.0), 3.0]
    fit = least_squares(residual, initial, bounds=(lower, upper),
                        max_nfev=300, ftol=1e-9, xtol=1e-9, gtol=1e-9)
    report = {
        "schema": ("matrix.localized_gfn2_true_eri_atomic_tilt_fit.v1" if atomic_tilt
                   else "matrix.localized_gfn2_true_eri_tilt_fit.v1"),
        "fit_data": str(DATA.relative_to(ROOT)),
        "eri_data": str(ERI_DATA.relative_to(ROOT)),
        "model": "GFN2 plus -0.5 sqrt(lambda_A lambda_B) K_ref^2/Delta_ref exp{[2(K'/K+tilt_AB)-g]x+[logK''+shape]x^2}",
        "fixed_gap_log_slope_per_bohr": GAP_SLOPE,
        "parameters": dict(zip(names, fit.x.tolist(), strict=True)),
        "adjustable_parameters": len(names),
        "fit_counts": {"train_harmonic": len(train), "train_indexed": len(indexed)},
        "fit_weights": {"harmonic_stretch": HARMONIC_CURVATURE_WEIGHT,
                        "indexed_gradient": INDEXED_WEIGHT},
        "optimizer": {"success": bool(fit.success), "message": str(fit.message),
                      "evaluations": int(fit.nfev), "cost": float(fit.cost)},
        "scores": {split: _score([case for case in cases if case["split"] == split], fit.x, radial_values)
                   for split in ("train_geometry", "train", "validation", "external_validation")},
        "selection_status": "experimental: optimized geometry remains worse than atomic Morse, though harmonic frequency MAE improves; not promoted",
        "optimized_geometry_validation": str((
            ROOT / ("docs/reports/localized_gfn2_lcb26_optimized_validation_true_eri_atomic_tilt_20261003.json"
                    if atomic_tilt else "docs/reports/localized_gfn2_lcb26_optimized_validation_true_eri_20261003.json")
        ).relative_to(ROOT)),
        "optimized_force_constant_validation": str((
            ROOT / ("docs/reports/localized_gfn2_lcb26_true_eri_atomic_tilt_force_constants_20261003.json"
                    if atomic_tilt else "docs/reports/localized_gfn2_lcb26_true_eri_force_constants_20261003.json")
        ).relative_to(ROOT)),
        "limitations": ["Only 11 harmonic training cases and indexed H,C,N,O geometry records.",
                        "ERI orbital response is frozen in the radial Taylor continuation.",
                        "The shared gap slope comes from H2 and H2O pilots, not analytic GFN2 response."],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"parameters": report["parameters"], "scores": report["scores"]}, indent=2))


if __name__ == "__main__":
    main(atomic_tilt="--atomic-tilt" in sys.argv[1:])
