"""Fit a Morse-like coupling anchored by the GFN2 on-site transition integral."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import least_squares

from audit_targets import ROOT
from fit_intrabond_orbital_integral import _prepare_integral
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


REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_orbital_morse_fit_20261003.json"
ELEMENTS = ("H", "C", "N", "O")
ELEMENT_INDEX = {name: index for index, name in enumerate(ELEMENTS)}
NAMES = ("atomic_H", "atomic_C", "atomic_N", "atomic_O",
         "atomic_decay_H", "atomic_decay_C",
         "atomic_decay_N", "atomic_decay_O",
         "synthon_abs_charge", "synthon_delocalization",
         "bond_order_exponent", "morse_shape")


def radial_values(case: dict, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    atomic = parameters[:4]
    atomic_decays = parameters[4:8]
    synthon_response = parameters[8:10]
    order_exponent, shape = parameters[10:]
    decay = 0.5 * (atomic_decays[case["left_element"]]
                   + atomic_decays[case["right_element"]])
    bond_log_strength = (
        0.5 * (np.log(atomic[case["left_element"]])
               + np.log(atomic[case["right_element"]]))
        + 0.5 * (case["bond_features"] @ synthon_response)
        + order_exponent * (np.log(case["order"])
                            -(case["distance"]-case["reference_distance"])/ORDER_DECAY_BOHR)
    )
    x = case["distance"] - case["center"]
    y = np.exp(-decay*x)
    radial = (1.0+shape)*y - shape*y*y
    radial_first = decay*(-(1.0+shape)*y+2.0*shape*y*y)
    radial_second = decay*decay*((1.0+shape)*y-4.0*shape*y*y)
    order_slope = order_exponent/ORDER_DECAY_BOHR
    on_site_integral = case["transition_charge_squared"]*(
        case["hardness_a"]+case["hardness_b"])
    amplitude = np.exp(bond_log_strength)*on_site_integral
    coupling = amplitude*radial
    coupling_first = amplitude*(radial_first-order_slope*radial)
    coupling_second = amplitude*(radial_second-2.0*order_slope*radial_first
                                 + order_slope*order_slope*radial)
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
    initial = np.r_[np.ones(4), np.full(4, 1.0), np.zeros(2), 0.0, 0.0]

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

    lower = np.r_[np.full(4, 0.01), np.full(4, 0.1), np.full(2, -3.0), -2.0, -2.0]
    upper = np.r_[np.full(4, 10.0), np.full(4, 4.0), np.full(2, 3.0), 2.0, 2.0]
    fit = least_squares(residual, initial, bounds=(lower, upper),
                        max_nfev=200, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    scores = {split: _score([case for case in cases if case["split"] == split], fit.x)
              for split in ("train_geometry", "train", "validation", "external_validation")}
    report = {
        "schema": "matrix.localized_gfn2_lcb26_intrabond_orbital_morse_fit.v1",
        "fit_data": str(DATA.relative_to(ROOT)),
        "model": "GFN2 reference plus intrabond -K(R)^2/[2 Delta_ref]",
        "orbital_integral_anchor": "w_A w_B (eta_A+eta_B), on-site GFN2 transition-charge integral; inter-site monopole omitted after cancellation diagnostic",
        "atomic_combination_rule": "geometric mean of atomic strengths",
        "atomic_synthon_modulation": "sqrt(k_Za k_Zb) exp[0.5 c_q (abs(q_a)+abs(q_b))+0.5 c_d (d_a+d_b-2)]",
        "bond_order_modulation": "Pauling B(R)^nu, B(R)=B_ref exp[-(R-R_ref)/(0.30 angstrom)]",
        "radial_modulation": "f=(1+c)exp[-a(R-R0)]-c exp[-2a(R-R0)]; a=mean(a_Za,a_Zb); local near-equilibrium model",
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
        "selection_status": "not selected; no accuracy gain over atomic Morse without orbital integral anchor",
        "optimized_geometry_validation": "docs/reports/localized_gfn2_lcb26_optimized_validation_orbital_morse_20261003.json",
        "optimized_force_constant_validation": "docs/reports/localized_gfn2_lcb26_orbital_morse_force_constants_20261003.json",
        "limitations": ["GFN2 nonlocal terms are unchanged.",
                        "Atomic synthons and local gap are frozen at the reference geometry.",
                        "The Morse-like coupling may grow under strong compression; use only near equilibrium.",
                        "H,C,N,O neutral singlets only; held-out set is exploratory, not blind."],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"optimizer": report["optimizer"], "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
