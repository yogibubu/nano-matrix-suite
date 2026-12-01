"""Fit atomic intrabond strengths with continuous synthon and bond-order response."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import least_squares

from audit_targets import ROOT
from fit_intrabond_synthon_continuous import (
    COEFFICIENT_REGULARIZATION,
    CURVATURE_SCALE,
    GRADIENT_SCALE,
    HARMONIC_CURVATURE_WEIGHT,
    HARMONIC_GRADIENT_WEIGHT,
    INDEXED_WEIGHT,
    ORDER_DECAY_BOHR,
    _prepare,
)
from fit_local_geminal import DATA, _corrected_gradient, _corrected_hessian, _stretch_residuals


REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_atomic_fit_20261003.json"
ELEMENTS = ("H", "C", "N", "O")
ELEMENT_INDEX = {name: index for index, name in enumerate(ELEMENTS)}
NAMES = ("atomic_H", "atomic_C", "atomic_N", "atomic_O",
         "atomic_radial_slope_H", "atomic_radial_slope_C",
         "atomic_radial_slope_N", "atomic_radial_slope_O",
         "synthon_abs_charge", "synthon_delocalization",
         "bond_order_exponent", "beta_per_bohr2")


def _prepare_atomic(raw: dict) -> dict:
    case = _prepare(raw)
    atoms = case["bonds"]
    symbols = raw["symbols"]
    synthons = raw["atomic_synthons"]
    case["left_element"] = np.asarray([ELEMENT_INDEX[symbols[left]] for left in atoms[:, 0]])
    case["right_element"] = np.asarray([ELEMENT_INDEX[symbols[right]] for right in atoms[:, 1]])
    case["atomic_features"] = np.asarray([
        (abs(s["charge"]), s["delocalization"] - 1.0)
        for s in synthons
    ], dtype=float)
    case["bond_features"] = case["atomic_features"][atoms[:, 0]] + case["atomic_features"][atoms[:, 1]]
    return case


def radial_values(case: dict, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    atomic = parameters[:4]
    atomic_slopes = parameters[4:8]
    synthon_response = parameters[8:10]
    order_exponent, beta = parameters[10:]
    radial_slope = 0.5 * (atomic_slopes[case["left_element"]]
                          + atomic_slopes[case["right_element"]])
    bond_log_strength = (
        0.5 * (np.log(atomic[case["left_element"]])
               + np.log(atomic[case["right_element"]]))
        + 0.5 * (case["bond_features"] @ synthon_response)
        + order_exponent * np.log(case["order"])
    )
    x = case["distance"] - case["center"]
    # B(R)=B_ref exp[-(R-R_ref)/ORDER_DECAY_BOHR].
    log_strength = bond_log_strength + radial_slope*x - beta*x*x
    strength = np.exp(log_strength)
    energy = -0.5 * strength*strength / case["gap"]
    log_first = radial_slope - 2.0*beta*x - order_exponent/ORDER_DECAY_BOHR
    first = 2.0 * energy * log_first
    second = energy * (4.0*log_first*log_first - 4.0*beta)
    return energy, first, second


def _score(cases: list[dict], parameters: np.ndarray) -> dict:
    gradient_before = []
    gradient_after = []
    hessian_before = []
    hessian_after = []
    for case in cases:
        _, first, second = radial_values(case, parameters)
        gradient_before.append(float(np.sqrt(np.mean(case["baseline_gradient"]**2))))
        gradient_after.append(float(np.sqrt(np.mean(_corrected_gradient(case, first)**2))))
        if case["baseline_hessian"] is not None:
            hessian_before.append(float(np.sqrt(np.mean(
                (case["baseline_hessian"]-case["reference_hessian"])**2))))
            hessian_after.append(float(np.sqrt(np.mean(
                (_corrected_hessian(case, first, second)-case["reference_hessian"])**2))))
    return {"cases": len(cases),
            "mean_gradient_rms_before_hartree_per_bohr": float(np.mean(gradient_before)),
            "mean_gradient_rms_after_hartree_per_bohr": float(np.mean(gradient_after)),
            "mean_cartesian_hessian_rms_before_hartree_per_bohr2":
                float(np.mean(hessian_before)) if hessian_before else None,
            "mean_cartesian_hessian_rms_after_hartree_per_bohr2":
                float(np.mean(hessian_after)) if hessian_after else None}


def main() -> None:
    data = json.loads(DATA.read_text())
    cases = [_prepare_atomic(raw) for raw in data["cases"]]
    indexed = [case for case in cases if case["split"] == "train_geometry"]
    harmonic = [case for case in cases if case["split"] == "train"]
    initial = np.r_[np.full(4, 0.15), np.full(4, -1.0), np.zeros(2), 0.0, 1.0]

    def residual(parameters: np.ndarray) -> np.ndarray:
        parts = []
        for group, weight in ((indexed, INDEXED_WEIGHT), (harmonic, HARMONIC_GRADIENT_WEIGHT)):
            for case in group:
                _, first, _ = radial_values(case, parameters)
                gradient = _corrected_gradient(case, first)
                parts.append(np.sqrt(weight) * gradient.ravel() /
                             (GRADIENT_SCALE * np.sqrt(len(group)*gradient.size)))
        for case in harmonic:
            _, first, second = radial_values(case, parameters)
            stretch = _stretch_residuals(case, _corrected_hessian(case, first, second))
            parts.append(np.sqrt(HARMONIC_CURVATURE_WEIGHT) * stretch /
                         (CURVATURE_SCALE * np.sqrt(len(harmonic)*max(len(stretch), 1))))
        parts.append(np.sqrt(COEFFICIENT_REGULARIZATION) * parameters[4:11])
        return np.concatenate(parts)

    lower = np.r_[np.full(4, 0.005), np.full(4, -3.0), np.full(2, -3.0), -2.0, 0.1]
    upper = np.r_[np.full(4, 1.0), np.full(4, 3.0), np.full(2, 3.0), 2.0, 8.0]
    fit = least_squares(residual, initial, bounds=(lower, upper),
                        max_nfev=200, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    scores = {split: _score([case for case in cases if case["split"] == split], fit.x)
              for split in ("train_geometry", "train", "validation", "external_validation")}
    report = {
        "schema": "matrix.localized_gfn2_lcb26_intrabond_atomic_fit.v2",
        "fit_data": str(DATA.relative_to(ROOT)),
        "model": "GFN2 reference plus intrabond -K(R)^2/[2 Delta_ref]",
        "atomic_combination_rule": "geometric mean of atomic strengths",
        "atomic_synthon_modulation": "k_Z exp[c_q abs(q)+c_d(delocalization-1)]",
        "bond_order_modulation": "Pauling B(R)^nu, B(R)=B_ref exp[-(R-R_ref)/(0.30 angstrom)]",
        "radial_modulation": "exp[mean(s_Za,s_Zb)*(R-R0)-beta(R-R0)^2] with Pyykko R0 fixed at reference",
        "coefficient_names": NAMES, "coefficients": fit.x.tolist(),
        "adjustable_correction_parameters": len(fit.x),
        "fit_objective": {
            "indexed_gradient_group_weight": INDEXED_WEIGHT,
            "harmonic_gradient_group_weight": HARMONIC_GRADIENT_WEIGHT,
            "harmonic_curvature_group_weight": HARMONIC_CURVATURE_WEIGHT,
            "gradient_scale_hartree_per_bohr": GRADIENT_SCALE,
            "curvature_scale_hartree_per_bohr2": CURVATURE_SCALE,
            "regularization": COEFFICIENT_REGULARIZATION,
            "bounds": [lower.tolist(), upper.tolist()],
        },
        "optimizer": {"success": bool(fit.success), "message": str(fit.message),
                      "evaluations": int(fit.nfev), "cost": float(fit.cost)},
        "scores": scores,
        "selection_status": "experimental; optimized bond MAE remains worse than v2",
        "limitations": ["GFN2 nonlocal terms are unchanged.",
                        "Atomic synthons and local gap are frozen at the reference geometry.",
                        "H,C,N,O neutral singlets only; held-out set is exploratory, not blind."],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"optimizer": report["optimizer"], "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
