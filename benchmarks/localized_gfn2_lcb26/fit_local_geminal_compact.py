"""Fit a 12-coefficient intrabond coupling shared across H/C/N/O bonds."""

from __future__ import annotations

from collections import Counter
import json

import numpy as np
from scipy.optimize import least_squares

from audit_targets import ROOT
from fit_local_geminal import (
    DATA,
    MINIMUM_CLASS_BONDS,
    _corrected_gradient,
    _corrected_hessian,
    _stretch_residuals,
)
from fit_local_geminal_v3 import (
    BOND_ORDER_DECAY_BOHR,
    PAULING_ELECTRONEGATIVITY,
    _prepare_descriptors,
)


PREVIOUS = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_v3_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_compact_20261003.json"
GRADIENT_SCALE = 0.005
CURVATURE_SCALE = 0.02
INDEXED_WEIGHT = 0.25
HARMONIC_GRADIENT_WEIGHT = 1.0
HARMONIC_CURVATURE_WEIGHT = 0.5
COEFFICIENT_REGULARIZATION = 0.001


def _features(case: dict, order: np.ndarray) -> tuple[np.ndarray, ...]:
    chi_a = np.asarray([
        PAULING_ELECTRONEGATIVITY[name[0]] for name in case["class_names"]
    ])
    chi_b = np.asarray([
        PAULING_ELECTRONEGATIVITY[name[1]] for name in case["class_names"]
    ])
    return (
        order - 1.0,
        0.5 * (chi_a + chi_b) - 2.7,
        np.abs(chi_a - chi_b),
        case["polarization"] - 0.05,
    )


def radial_values(
    case: dict, parameters: np.ndarray, gap_model: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = case["classes"]
    distance = case["distance"]
    x = distance - gap_model[indices, 1]
    order = case["order"]
    order_first = -order / BOND_ORDER_DECAY_BOHR
    order_second = order / BOND_ORDER_DECAY_BOHR**2
    ob, mean_chi, delta_chi, polarization = _features(case, order)
    (a0, a_order, a_order2, a_mean_chi, a_delta_chi, a_polar,
     b0, b_order, b_delta_chi, b_polar, c, beta) = parameters
    linear = b0 + b_order * ob + b_delta_chi * delta_chi + b_polar * polarization
    polynomial = (
        a0 + a_order * ob + a_order2 * ob**2
        + a_mean_chi * mean_chi + a_delta_chi * delta_chi
        + a_polar * polarization + x * linear + c * x**2
    )
    order_partial = a_order + 2.0 * a_order2 * ob + x * b_order
    polynomial_first = order_first * order_partial + linear + 2.0 * c * x
    polynomial_second = (
        order_second * order_partial + 2.0 * a_order2 * order_first**2
        + 2.0 * b_order * order_first + 2.0 * c
    )
    envelope = np.exp(-beta * x**2)
    q = envelope * polynomial
    dq = envelope * (polynomial_first - 2.0 * beta * x * polynomial)
    d2q = envelope * (
        polynomial_second - 4.0 * beta * x * polynomial_first
        + (4.0 * beta**2 * x**2 - 2.0 * beta) * polynomial
    )
    slope = gap_model[indices, 2]
    inverse_gap = np.exp(-slope * x) / gap_model[indices, 0]
    energy = -0.5 * inverse_gap * q**2
    first = -inverse_gap * (q * dq - 0.5 * slope * q**2)
    second = -inverse_gap * (
        dq**2 + q * d2q - 2.0 * slope * q * dq + 0.5 * slope**2 * q**2
    )
    return energy, first, second


def _initial_from_previous(
    cases: list[dict], old: dict, gap_model: np.ndarray,
) -> np.ndarray:
    rows = []
    targets = []
    weights = []
    counts = Counter(name for case in cases for name in case["class_names"])
    for case in cases:
        indices = case["classes"]
        x = case["distance"] - gap_model[indices, 1]
        ob, mean_chi, delta_chi, polarization = _features(case, case["order"])
        rows.extend(np.column_stack((
            np.ones_like(x), ob, ob**2, mean_chi, delta_chi, polarization,
            x, x * ob, x * delta_chi, x * polarization, x**2,
        )))
        for index, name in enumerate(case["class_names"]):
            item = old["classes"][name]
            order_coefficient = (
                old["d_order_hartree"]
                + old["d_electronegativity_hartree"] * delta_chi[index]
            )
            target = (
                item["amplitude_a_hartree"]
                + item["linear_b_hartree_per_bohr"] * x[index]
                + item["quadratic_c_hartree_per_bohr2"] * x[index]**2
                + order_coefficient * (
                    case["order"][index] - item["median_pauling_order"]
                )
                + old["d_orbital_polarization_hartree"] * (
                    case["polarization"][index]
                    - item["median_bonding_polarization"]
                )
            )
            targets.append(target)
            weights.append(1.0 / np.sqrt(counts[name]))
    matrix = np.asarray(rows) * np.asarray(weights)[:, None]
    target = np.asarray(targets) * np.asarray(weights)
    coefficients = np.linalg.lstsq(matrix, target, rcond=1.0e-8)[0]
    return np.r_[coefficients, old["beta_per_bohr2"]]


def _score(cases: list[dict], parameters: np.ndarray, gap_model: np.ndarray) -> dict:
    gradient_before = []
    gradient_after = []
    stretches_before = []
    stretches_after = []
    hessian_before = []
    hessian_after = []
    for case in cases:
        _, first, second = radial_values(case, parameters, gap_model)
        gradient_before.append(float(np.sqrt(np.mean(case["baseline_gradient"] ** 2))))
        gradient_after.append(float(np.sqrt(np.mean(
            _corrected_gradient(case, first) ** 2
        ))))
        if case["baseline_hessian"] is not None:
            corrected = _corrected_hessian(case, first, second)
            stretches_before.extend(_stretch_residuals(case, case["baseline_hessian"]))
            stretches_after.extend(_stretch_residuals(case, corrected))
            hessian_before.append(float(np.sqrt(np.mean(
                (case["baseline_hessian"] - case["reference_hessian"]) ** 2
            ))))
            hessian_after.append(float(np.sqrt(np.mean(
                (corrected - case["reference_hessian"]) ** 2
            ))))
    return {
        "cases": len(cases),
        "mean_gradient_rms_before_hartree_per_bohr": float(np.mean(gradient_before)),
        "mean_gradient_rms_after_hartree_per_bohr": float(np.mean(gradient_after)),
        "stretch_curvature_rms_before_hartree_per_bohr2": (
            float(np.sqrt(np.mean(np.square(stretches_before)))) if stretches_before else None
        ),
        "stretch_curvature_rms_after_hartree_per_bohr2": (
            float(np.sqrt(np.mean(np.square(stretches_after)))) if stretches_after else None
        ),
        "mean_cartesian_hessian_rms_before_hartree_per_bohr2": (
            float(np.mean(hessian_before)) if hessian_before else None
        ),
        "mean_cartesian_hessian_rms_after_hartree_per_bohr2": (
            float(np.mean(hessian_after)) if hessian_after else None
        ),
    }


def main() -> None:
    data = json.loads(DATA.read_text())
    old = json.loads(PREVIOUS.read_text())
    training_raw = [case for case in data["cases"] if case["split"] in {"train_geometry", "train"}]
    counts = Counter(bond["class"] for case in training_raw for bond in case["bonds"])
    names = tuple(sorted(name for name, count in counts.items() if count >= MINIMUM_CLASS_BONDS))
    types = {name: index for index, name in enumerate(names)}
    gap_model = np.asarray([
        (old["classes"][name]["gap_at_median_hartree"],
         old["classes"][name]["median_distance_bohr"],
         old["classes"][name]["gap_log_slope_per_bohr"])
        for name in names
    ])
    cases = []
    for raw in data["cases"]:
        case = _prepare_descriptors(raw, types)
        case["class_names"] = tuple(
            bond["class"] for bond in raw["bonds"] if bond["class"] in types
        )
        cases.append(case)
    indexed = [case for case in cases if case["split"] == "train_geometry"]
    harmonic = [case for case in cases if case["split"] == "train"]
    initial = _initial_from_previous(indexed + harmonic, old, gap_model)

    def residual(parameters: np.ndarray) -> np.ndarray:
        parts = []
        for group, weight in ((indexed, INDEXED_WEIGHT),
                              (harmonic, HARMONIC_GRADIENT_WEIGHT)):
            for case in group:
                _, first, _ = radial_values(case, parameters, gap_model)
                gradient = _corrected_gradient(case, first)
                parts.append(np.sqrt(weight) * gradient.ravel() / (
                    GRADIENT_SCALE * np.sqrt(len(group) * gradient.size)
                ))
        for case in harmonic:
            _, first, second = radial_values(case, parameters, gap_model)
            hessian = _corrected_hessian(case, first, second)
            stretches = _stretch_residuals(case, hessian)
            parts.append(np.sqrt(HARMONIC_CURVATURE_WEIGHT) * stretches / (
                CURVATURE_SCALE * np.sqrt(len(harmonic) * max(len(stretches), 1))
            ))
        parts.append(np.sqrt(COEFFICIENT_REGULARIZATION) * parameters[:-1])
        return np.concatenate(parts)

    lower = np.r_[np.full(11, -1.0), 0.1]
    upper = np.r_[np.full(11, 1.0), 8.0]
    fit = least_squares(
        residual, initial, bounds=(lower, upper),
        max_nfev=180, ftol=1.0e-8, xtol=1.0e-8, gtol=1.0e-8,
    )
    splits = {
        split: _score([case for case in cases if case["split"] == split], fit.x, gap_model)
        for split in ("train_geometry", "train", "validation", "external_validation")
    }
    report = {
        "schema": "matrix.localized_gfn2_lcb26_geminal_fit.compact.v1",
        "fit_data": str(DATA.relative_to(ROOT)),
        "previous_fit": str(PREVIOUS.relative_to(ROOT)),
        "adjustable_correction_parameters": 12,
        "energy_per_bond": "-exp[-2 beta x^2] P(B,chi_mean,abs(DeltaChi),p,x)^2/(2 Delta_class(R)); P has 11 shared coefficients",
        "bond_order_definition": "ORACLE Pauling B(R), dB/dR=-B/(0.30 angstrom)",
        "polarization_definition": data["bonding_polarization_definition"],
        "polarization_response": "fixed during each local geometry optimization",
        "electronegativity_values_pauling": PAULING_ELECTRONEGATIVITY,
        "coefficient_names": [
            "a0", "a_order", "a_order_squared", "a_mean_chi", "a_delta_chi",
            "a_polarization", "b0", "b_order", "b_delta_chi", "b_polarization",
            "c_quadratic_distance", "beta_per_bohr2",
        ],
        "coefficients": fit.x.tolist(),
        "fixed_gfn2_gap_classes": {
            name: {
                "training_bonds": counts[name],
                "gap_at_median_hartree": float(gap_model[index, 0]),
                "median_distance_bohr": float(gap_model[index, 1]),
                "gap_log_slope_per_bohr": float(gap_model[index, 2]),
            }
            for name, index in types.items()
        },
        "fit_objective": {
            "indexed_gradient_group_weight": INDEXED_WEIGHT,
            "harmonic_gradient_group_weight": HARMONIC_GRADIENT_WEIGHT,
            "harmonic_curvature_group_weight": HARMONIC_CURVATURE_WEIGHT,
            "gradient_scale_hartree_per_bohr": GRADIENT_SCALE,
            "curvature_scale_hartree_per_bohr2": CURVATURE_SCALE,
            "coefficient_regularization": COEFFICIENT_REGULARIZATION,
        },
        "optimizer": {
            "success": bool(fit.success), "message": str(fit.message),
            "evaluations": int(fit.nfev), "cost": float(fit.cost),
        },
        "scores": splits,
        "limitations": [
            "The GFN2-derived class gap has fixed per-class interpolation values, not 12 globally shared parameters.",
            "Bond-orbital polarization is frozen during geometry optimization.",
            "Only H,C,N,O neutral singlets are included.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"optimizer": report["optimizer"], "scores": splits}, indent=2))


if __name__ == "__main__":
    main()
