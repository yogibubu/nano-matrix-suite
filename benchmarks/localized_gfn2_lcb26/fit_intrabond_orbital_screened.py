"""Fit atomic scales with one screened inter-site transition-charge term."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import least_squares

from audit_targets import ROOT
from fit_intrabond_atomic_synthons import _prepare_atomic
from fit_intrabond_synthon_continuous import (
    COEFFICIENT_REGULARIZATION,
    CURVATURE_SCALE,
    GRADIENT_SCALE,
    HARMONIC_CURVATURE_WEIGHT,
    HARMONIC_GRADIENT_WEIGHT,
    INDEXED_WEIGHT,
    ORDER_DECAY_BOHR,
)
from fit_local_geminal import DATA, _corrected_gradient, _corrected_hessian, _stretch_residuals


REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_orbital_screened_fit_20261003.json"
ELEMENTS = ("H", "C", "N", "O")
# Last (valence) GFN2 shell hardness for each element; read-only model constants.
VALENCE_HARDNESS_HARTREE = np.asarray((0.405771, 0.594848644937,
                                       0.5152519503756, 0.5195457349920001))
NAMES = ("atomic_scale_H", "atomic_scale_C", "atomic_scale_N", "atomic_scale_O",
         "synthon_abs_charge", "synthon_delocalization", "bond_order_exponent",
         "interatomic_screening")


def _prepare_integral(raw: dict) -> dict:
    case = _prepare_atomic(raw)
    weights = np.asarray([bond["bonding_lowdin_weights"] for bond in raw["bonds"]])
    case["transition_charge_squared"] = weights[:, 0]*weights[:, 1]
    case["hardness_a"] = VALENCE_HARDNESS_HARTREE[case["left_element"]]
    case["hardness_b"] = VALENCE_HARDNESS_HARTREE[case["right_element"]]
    return case


def radial_values(case: dict, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scales = parameters[:4]
    synthon = parameters[4:6]
    exponent = parameters[6]
    screening = parameters[7]
    a = case["hardness_a"]
    b = case["hardness_b"]
    distance = case["distance"]
    mean = 0.5*(a+b)
    shifted = distance*distance+mean**-2
    gamma = shifted**-0.5
    gamma_first = -distance*shifted**-1.5
    gamma_second = (2.0*distance*distance-mean**-2)*shifted**-2.5
    coulomb = a+b-2.0*screening*gamma
    coulomb_first = -2.0*screening*gamma_first
    coulomb_second = -2.0*screening*gamma_second
    amplitude = (
        np.sqrt(scales[case["left_element"]]*scales[case["right_element"]])
        * np.exp(0.5*(case["bond_features"] @ synthon))
        * (case["order"]*np.exp(-(
            distance-case["reference_distance"])/ORDER_DECAY_BOHR))**exponent
        * case["transition_charge_squared"]
    )
    order_slope = exponent/ORDER_DECAY_BOHR
    coupling = amplitude*coulomb
    coupling_first = amplitude*(coulomb_first-order_slope*coulomb)
    coupling_second = amplitude*(coulomb_second-2.0*order_slope*coulomb_first
                                 + order_slope*order_slope*coulomb)
    inverse_gap = 1.0/case["gap"]
    energy = -0.5*inverse_gap*coupling*coupling
    first = -inverse_gap*coupling*coupling_first
    second = -inverse_gap*(coupling_first*coupling_first+coupling*coupling_second)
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
    cases = [_prepare_integral(raw) for raw in data["cases"]]
    indexed = [case for case in cases if case["split"] == "train_geometry"]
    harmonic = [case for case in cases if case["split"] == "train"]
    initial = np.r_[np.ones(4), np.zeros(2), 1.0, 0.5]

    def residual(parameters: np.ndarray) -> np.ndarray:
        parts = []
        for group, weight in ((indexed, INDEXED_WEIGHT), (harmonic, HARMONIC_GRADIENT_WEIGHT)):
            for case in group:
                _, first, _ = radial_values(case, parameters)
                gradient = _corrected_gradient(case, first)
                parts.append(np.sqrt(weight)*gradient.ravel()/
                             (GRADIENT_SCALE*np.sqrt(len(group)*gradient.size)))
        for case in harmonic:
            _, first, second = radial_values(case, parameters)
            stretch = _stretch_residuals(case, _corrected_hessian(case, first, second))
            parts.append(np.sqrt(HARMONIC_CURVATURE_WEIGHT)*stretch/
                         (CURVATURE_SCALE*np.sqrt(len(harmonic)*max(len(stretch), 1))))
        parts.append(np.sqrt(COEFFICIENT_REGULARIZATION)*np.r_[
            parameters[:4]-1.0, parameters[4:7], parameters[7]-1.0])
        return np.concatenate(parts)

    lower = np.r_[np.full(4, 0.01), np.full(2, -3.0), 0.1, 0.0]
    upper = np.r_[np.full(4, 10.0), np.full(2, 3.0), 3.0, 1.0]
    fit = least_squares(residual, initial, bounds=(lower, upper),
                        max_nfev=200, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    scores = {split: _score([case for case in cases if case["split"] == split], fit.x)
              for split in ("train_geometry", "train", "validation", "external_validation")}
    report = {
        "schema": "matrix.localized_gfn2_lcb26_orbital_screened_fit.v1",
        "fit_data": str(DATA.relative_to(ROOT)),
        "integral_definition": "K0 = w_A w_B [eta_A+eta_B-2 chi gamma_AB(R)], gamma_AB=(R^2+mean(eta_A,eta_B)^-2)^-1/2; chi is a single global screening factor",
        "orbital_definition": "w_A,w_B are squared Lowdin coefficients of the local 2x2 GFN2 bonding orbital; antibonding transition charges are ±sqrt(w_A w_B)",
        "denominator": "local generalized 2x2 GFN2 antibonding-minus-bonding gap, frozen at reference",
        "atomic_combination": "geometric mean of four positive atomic scale factors; continuous charge/delocalization and Pauling-order modulation",
        "valence_hardness_hartree": dict(zip(ELEMENTS, VALENCE_HARDNESS_HARTREE.tolist(), strict=True)),
        "coefficient_names": NAMES, "coefficients": fit.x.tolist(),
        "adjustable_correction_parameters": len(fit.x),
        "fit_objective": {"indexed_gradient_group_weight": INDEXED_WEIGHT,
                          "harmonic_gradient_group_weight": HARMONIC_GRADIENT_WEIGHT,
                          "harmonic_curvature_group_weight": HARMONIC_CURVATURE_WEIGHT,
                          "gradient_scale_hartree_per_bohr": GRADIENT_SCALE,
                          "curvature_scale_hartree_per_bohr2": CURVATURE_SCALE,
                          "regularization": COEFFICIENT_REGULARIZATION,
                          "bounds": [lower.tolist(), upper.tolist()]},
        "optimizer": {"success": bool(fit.success), "message": str(fit.message),
                      "evaluations": int(fit.nfev), "cost": float(fit.cost)},
        "scores": scores,
        "selection_status": "rejected; optimized bond MAE 0.01209 angstrom exceeds uncorrected GFN2 0.00612 angstrom",
        "optimized_geometry_validation": "docs/reports/localized_gfn2_lcb26_optimized_validation_orbital_screened_20261003.json",
        "limitations": ["The screened transition-charge monopole contraction approximates the full two-electron integral.",
                        "Local orbital coefficients and gap are frozen at reference geometry.",
                        "H,C,N,O neutral singlets only; held-out set is exploratory, not blind."],
    }
    REPORT.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"optimizer": report["optimizer"], "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
