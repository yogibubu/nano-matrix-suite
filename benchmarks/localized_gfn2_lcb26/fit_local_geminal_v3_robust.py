"""Fit the same bond-descriptor model with a training-only tail penalty."""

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
    _prepare_case,
    _stretch_residuals,
)
from fit_local_geminal_v2 import (
    CURVATURE_SCALE,
    GRADIENT_SCALE,
    HARMONIC_CURVATURE_GROUP_WEIGHT,
    HARMONIC_GRADIENT_GROUP_WEIGHT,
    INDEXED_GROUP_WEIGHT,
    SHAPE_REGULARIZATION,
)


PREVIOUS = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_v3_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_v3_robust_20261003.json"
PAULING_ELECTRONEGATIVITY = {"H": 2.20, "C": 2.55, "N": 3.04, "O": 3.44}
BOND_ORDER_DECAY_BOHR = 0.30 * 1.8897261246257702
DESCRIPTOR_REGULARIZATION = 0.01
BOND_PROJECTED_FORCE_SCALE = 0.003
BOND_PROJECTED_FORCE_GROUP_WEIGHT = 0.5


def _prepare_descriptors(raw: dict, types: dict[str, int]) -> dict:
    case = _prepare_case(raw, types)
    bonds = [bond for bond in raw["bonds"] if bond["class"] in types]
    case["order"] = np.asarray([bond["pauling_order"] for bond in bonds])
    case["polarization"] = np.asarray([
        bond["bonding_coefficient_weight_difference"] for bond in bonds
    ])
    case["electronegativity_difference"] = np.asarray([
        abs(PAULING_ELECTRONEGATIVITY[bond["class"][0]]
            - PAULING_ELECTRONEGATIVITY[bond["class"][1]])
        for bond in bonds
    ])
    return case


def radial_values(
    case: dict, parameters: np.ndarray, gap_model: np.ndarray,
    order_median: np.ndarray, polarization_median: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(gap_model)
    indices = case["classes"]
    distance = case["distance"]
    median = gap_model[indices, 1]
    gap_slope = gap_model[indices, 2]
    x = distance - median
    beta = float(parameters[3 * count])
    d_order, d_en, d_orbital = parameters[3 * count + 1:3 * count + 4]
    order = case["order"]
    order_difference = order - order_median[indices]
    polarization_difference = case["polarization"] - polarization_median[indices]
    order_coefficient = d_order + d_en * case["electronegativity_difference"]
    a = parameters[indices]
    b = parameters[count + indices]
    c = parameters[2 * count + indices]
    polynomial = (
        a + b * x + c * x**2 + order_coefficient * order_difference
        + d_orbital * polarization_difference
    )
    order_first = -order / BOND_ORDER_DECAY_BOHR
    order_second = order / BOND_ORDER_DECAY_BOHR**2
    polynomial_first = b + 2.0 * c * x + order_coefficient * order_first
    polynomial_second = 2.0 * c + order_coefficient * order_second
    envelope = np.exp(-beta * x**2)
    q = envelope * polynomial
    dq = envelope * (polynomial_first - 2.0 * beta * x * polynomial)
    d2q = envelope * (
        polynomial_second - 4.0 * beta * x * polynomial_first
        + (4.0 * beta**2 * x**2 - 2.0 * beta) * polynomial
    )
    inverse_gap = np.exp(-gap_slope * x) / gap_model[indices, 0]
    energy = -0.5 * inverse_gap * q**2
    first = -inverse_gap * (q * dq - 0.5 * gap_slope * q**2)
    second = -inverse_gap * (
        dq**2 + q * d2q - 2.0 * gap_slope * q * dq
        + 0.5 * gap_slope**2 * q**2
    )
    return energy, first, second


def _score(
    cases: list[dict], parameters: np.ndarray, gap_model: np.ndarray,
    order_median: np.ndarray, polarization_median: np.ndarray,
) -> dict:
    gradients_before = []
    gradients_after = []
    stretch_before = []
    stretch_after = []
    hessians_before = []
    hessians_after = []
    for case in cases:
        _, first, second = radial_values(
            case, parameters, gap_model, order_median, polarization_median
        )
        gradients_before.append(float(np.sqrt(np.mean(case["baseline_gradient"] ** 2))))
        gradients_after.append(float(np.sqrt(np.mean(
            _corrected_gradient(case, first) ** 2
        ))))
        if case["baseline_hessian"] is not None:
            corrected = _corrected_hessian(case, first, second)
            stretch_before.extend(_stretch_residuals(case, case["baseline_hessian"]))
            stretch_after.extend(_stretch_residuals(case, corrected))
            hessians_before.append(float(np.sqrt(np.mean(
                (case["baseline_hessian"] - case["reference_hessian"]) ** 2
            ))))
            hessians_after.append(float(np.sqrt(np.mean(
                (corrected - case["reference_hessian"]) ** 2
            ))))
    return {
        "cases": len(cases),
        "mean_gradient_rms_before_hartree_per_bohr": float(np.mean(gradients_before)),
        "mean_gradient_rms_after_hartree_per_bohr": float(np.mean(gradients_after)),
        "stretch_curvature_rms_before_hartree_per_bohr2": (
            float(np.sqrt(np.mean(np.square(stretch_before)))) if stretch_before else None
        ),
        "stretch_curvature_rms_after_hartree_per_bohr2": (
            float(np.sqrt(np.mean(np.square(stretch_after)))) if stretch_after else None
        ),
        "mean_cartesian_hessian_rms_before_hartree_per_bohr2": (
            float(np.mean(hessians_before)) if hessians_before else None
        ),
        "mean_cartesian_hessian_rms_after_hartree_per_bohr2": (
            float(np.mean(hessians_after)) if hessians_after else None
        ),
    }


def main() -> None:
    data = json.loads(DATA.read_text())
    old = json.loads(PREVIOUS.read_text())
    training = [case for case in data["cases"] if case["split"] in {"train_geometry", "train"}]
    counts = Counter(bond["class"] for case in training for bond in case["bonds"])
    names = tuple(sorted(name for name, count in counts.items() if count >= MINIMUM_CLASS_BONDS))
    if names != tuple(old["classes"]):
        raise RuntimeError("bond class selections differ")
    types = {name: index for index, name in enumerate(names)}
    gap_model = np.asarray([
        (old["classes"][name]["gap_at_median_hartree"],
         old["classes"][name]["median_distance_bohr"],
         old["classes"][name]["gap_log_slope_per_bohr"])
        for name in names
    ])
    orders = {name: [] for name in names}
    polarizations = {name: [] for name in names}
    for raw in training:
        for bond in raw["bonds"]:
            name = bond["class"]
            if name in types:
                orders[name].append(bond["pauling_order"])
                polarizations[name].append(bond["bonding_coefficient_weight_difference"])
    order_median = np.asarray([np.median(orders[name]) for name in names])
    polarization_median = np.asarray([
        np.median(polarizations[name]) for name in names
    ])
    cases = [_prepare_descriptors(raw, types) for raw in data["cases"]]
    indexed = [case for case in cases if case["split"] == "train_geometry"]
    harmonic = [case for case in cases if case["split"] == "train"]
    count = len(names)
    initial = np.asarray(
        [old["classes"][name]["amplitude_a_hartree"] for name in names]
        + [old["classes"][name]["linear_b_hartree_per_bohr"] for name in names]
        + [old["classes"][name]["quadratic_c_hartree_per_bohr2"] for name in names]
        + [old["beta_per_bohr2"], old["d_order_hartree"],
           old["d_electronegativity_hartree"],
           old["d_orbital_polarization_hartree"]]
    )

    def residual(parameters: np.ndarray) -> np.ndarray:
        parts = []
        for group, weight in (
            (indexed, INDEXED_GROUP_WEIGHT),
            (harmonic, HARMONIC_GRADIENT_GROUP_WEIGHT),
        ):
            for case in group:
                _, first, _ = radial_values(
                    case, parameters, gap_model, order_median, polarization_median
                )
                gradient = _corrected_gradient(case, first)
                parts.append(np.sqrt(weight) * gradient.ravel() / (
                    GRADIENT_SCALE * np.sqrt(len(group) * gradient.size)
                ))
        for case in harmonic:
            _, first, second = radial_values(
                case, parameters, gap_model, order_median, polarization_median
            )
            gradient = _corrected_gradient(case, first)
            projections = np.asarray([
                (gradient[left] - gradient[right]) @ direction / 2.0
                for (left, right), direction in zip(
                    case["bonds"], case["direction"], strict=True
                )
            ])
            scaled = projections / BOND_PROJECTED_FORCE_SCALE
            tail = scaled * np.sqrt(1.0 + scaled**2)
            parts.append(
                np.sqrt(BOND_PROJECTED_FORCE_GROUP_WEIGHT) * tail
                / np.sqrt(len(harmonic) * max(len(tail), 1))
            )
            hessian = _corrected_hessian(case, first, second)
            stretches = _stretch_residuals(case, hessian)
            parts.append(np.sqrt(HARMONIC_CURVATURE_GROUP_WEIGHT) * stretches / (
                CURVATURE_SCALE * np.sqrt(len(harmonic) * max(len(stretches), 1))
            ))
        parts.append(np.sqrt(SHAPE_REGULARIZATION) * parameters[count:3 * count])
        parts.append(np.sqrt(DESCRIPTOR_REGULARIZATION) * parameters[3 * count + 1:])
        return np.concatenate(parts)

    lower = np.r_[np.zeros(count), np.full(2 * count, -1.0), 0.1, -1.0, -1.0, -1.0]
    upper = np.r_[np.full(count, 0.5), np.full(2 * count, 1.0), 8.0, 1.0, 1.0, 1.0]
    fit = least_squares(
        residual, initial, bounds=(lower, upper),
        max_nfev=180, ftol=1.0e-8, xtol=1.0e-8, gtol=1.0e-8,
    )
    splits = {
        split: _score(
            [case for case in cases if case["split"] == split],
            fit.x, gap_model, order_median, polarization_median,
        )
        for split in ("train_geometry", "train", "validation", "external_validation")
    }
    report = {
        "schema": "matrix.localized_gfn2_lcb26_geminal_fit.v3",
        "fit_variant": "training_bond_projected_force_tail_penalty",
        "fit_data": str(DATA.relative_to(ROOT)),
        "previous_fit": str(PREVIOUS.relative_to(ROOT)),
        "energy_per_bond": "-exp[-2 beta x^2] [a_class+b_class*x+c_class*x^2+(d_order+d_en*abs(DeltaChi))*(B-Bmedian_class)+d_orbital*(p-pmedian_class)]^2/(2 Delta_class(R))",
        "order_definition": "ORACLE Pauling order B(R), with dB/dR=-B/(0.30 angstrom)",
        "polarization_definition": data["bonding_polarization_definition"],
        "polarization_response": "p is frozen from the initial local two-level bond block during each geometry optimization",
        "electronegativity_values_pauling": PAULING_ELECTRONEGATIVITY,
        "fit_objective": {
            "indexed_geometry_gradient_group_weight": INDEXED_GROUP_WEIGHT,
            "mp2_harmonic_gradient_group_weight": HARMONIC_GRADIENT_GROUP_WEIGHT,
            "mp2_harmonic_stretch_curvature_group_weight": HARMONIC_CURVATURE_GROUP_WEIGHT,
            "gradient_scale_hartree_per_bohr": GRADIENT_SCALE,
            "curvature_scale_hartree_per_bohr2": CURVATURE_SCALE,
            "shape_regularization": SHAPE_REGULARIZATION,
            "descriptor_regularization": DESCRIPTOR_REGULARIZATION,
            "bond_projected_force_group_weight": BOND_PROJECTED_FORCE_GROUP_WEIGHT,
            "bond_projected_force_scale_hartree_per_bohr": BOND_PROJECTED_FORCE_SCALE,
            "bond_projected_force_tail_transform": "r sqrt(1+r^2)",
        },
        "optimizer": {
            "success": bool(fit.success), "message": str(fit.message),
            "evaluations": int(fit.nfev), "cost": float(fit.cost),
        },
        "beta_per_bohr2": float(fit.x[3 * count]),
        "d_order_hartree": float(fit.x[3 * count + 1]),
        "d_electronegativity_hartree": float(fit.x[3 * count + 2]),
        "d_orbital_polarization_hartree": float(fit.x[3 * count + 3]),
        "classes": {
            name: {
                "training_bonds": counts[name],
                "gap_at_median_hartree": float(gap_model[index, 0]),
                "median_distance_bohr": float(gap_model[index, 1]),
                "gap_log_slope_per_bohr": float(gap_model[index, 2]),
                "median_pauling_order": float(order_median[index]),
                "median_bonding_polarization": float(polarization_median[index]),
                "amplitude_a_hartree": float(fit.x[index]),
                "linear_b_hartree_per_bohr": float(fit.x[count + index]),
                "quadratic_c_hartree_per_bohr2": float(fit.x[2 * count + index]),
            }
            for name, index in types.items()
        },
        "excluded_classes": old["excluded_classes"],
        "scores": splits,
        "limitations": [
            "The gap remains a GFN2-derived class interpolant.",
            "Orbital polarization is fixed during each local optimization; its electronic response is not included.",
            "Only H,C,N,O neutral singlets are included.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "optimizer": report["optimizer"],
        "descriptor_coefficients": {
            "order": report["d_order_hartree"],
            "electronegativity": report["d_electronegativity_hartree"],
            "orbital_polarization": report["d_orbital_polarization_hartree"],
        },
        "scores": splits,
    }, indent=2))


if __name__ == "__main__":
    main()
