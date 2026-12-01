"""Fit a flexible local-pair coupling using H/C/N/O LCB26 training data."""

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


PREVIOUS = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_v2_20261003.json"
GRADIENT_SCALE = 0.005
CURVATURE_SCALE = 0.02
INDEXED_GROUP_WEIGHT = 0.25
HARMONIC_GRADIENT_GROUP_WEIGHT = 1.0
HARMONIC_CURVATURE_GROUP_WEIGHT = 0.5
SHAPE_REGULARIZATION = 0.01


def radial_values(
    case: dict, parameters: np.ndarray, gap_model: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(gap_model)
    indices = case["classes"]
    distance = case["distance"]
    gap_reference = gap_model[indices, 0]
    median = gap_model[indices, 1]
    slope = gap_model[indices, 2]
    beta = float(parameters[-1])
    a = parameters[indices]
    b = parameters[count + indices]
    c = parameters[2 * count + indices]
    x = distance - median
    envelope = np.exp(-beta * x**2)
    polynomial = a + b * x + c * x**2
    derivative = b + 2.0 * c * x
    q = envelope * polynomial
    dq = envelope * (derivative - 2.0 * beta * x * polynomial)
    d2q = envelope * (
        2.0 * c - 4.0 * beta * x * derivative
        + (4.0 * beta**2 * x**2 - 2.0 * beta) * polynomial
    )
    inverse_gap = np.exp(-slope * x) / gap_reference
    energy = -0.5 * inverse_gap * q**2
    first = -inverse_gap * (q * dq - 0.5 * slope * q**2)
    second = -inverse_gap * (
        dq**2 + q * d2q - 2.0 * slope * q * dq + 0.5 * slope**2 * q**2
    )
    return energy, first, second


def score(cases: list[dict], parameters: np.ndarray, gap_model: np.ndarray) -> dict:
    gradient_before = []
    gradient_after = []
    bond_residual_before = []
    bond_residual_after = []
    stretch_before = []
    stretch_after = []
    hessian_before = []
    hessian_after = []
    for case in cases:
        _, first, second = radial_values(case, parameters, gap_model)
        gradient = _corrected_gradient(case, first)
        gradient_before.append(float(np.sqrt(np.mean(case["baseline_gradient"] ** 2))))
        gradient_after.append(float(np.sqrt(np.mean(gradient**2))))
        for (left, right), direction in zip(case["bonds"], case["direction"], strict=True):
            bond_residual_before.append(float(
                (case["baseline_gradient"][left] - case["baseline_gradient"][right])
                @ direction / 2.0
            ))
            bond_residual_after.append(float(
                (gradient[left] - gradient[right]) @ direction / 2.0
            ))
        if case["baseline_hessian"] is not None:
            corrected = _corrected_hessian(case, first, second)
            stretch_before.extend(_stretch_residuals(case, case["baseline_hessian"]))
            stretch_after.extend(_stretch_residuals(case, corrected))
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
        "bond_projected_gradient_rms_before_hartree_per_bohr": float(np.sqrt(np.mean(np.square(bond_residual_before)))),
        "bond_projected_gradient_rms_after_hartree_per_bohr": float(np.sqrt(np.mean(np.square(bond_residual_after)))),
        "stretch_curvature_rms_before_hartree_per_bohr2": (
            float(np.sqrt(np.mean(np.square(stretch_before)))) if stretch_before else None
        ),
        "stretch_curvature_rms_after_hartree_per_bohr2": (
            float(np.sqrt(np.mean(np.square(stretch_after)))) if stretch_after else None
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
    training = [case for case in data["cases"] if case["split"] in {"train_geometry", "train"}]
    counts = Counter(bond["class"] for case in training for bond in case["bonds"])
    selected = tuple(sorted(name for name, count in counts.items() if count >= MINIMUM_CLASS_BONDS))
    if selected != tuple(old["classes"]):
        raise RuntimeError("old and new bond-class selections differ")
    types = {name: index for index, name in enumerate(selected)}
    gap_model = np.asarray([
        (old["classes"][name]["gap_at_median_hartree"],
         old["classes"][name]["median_distance_bohr"],
         old["classes"][name]["gap_log_slope_per_bohr"])
        for name in selected
    ])
    cases = [_prepare_case(raw, types) for raw in data["cases"]]
    indexed = [case for case in cases if case["split"] == "train_geometry"]
    harmonic = [case for case in cases if case["split"] == "train"]
    count = len(selected)
    old_beta = old["beta_per_bohr2"]
    a, b, c = [], [], []
    for name, (_, median, _) in zip(selected, gap_model, strict=True):
        previous = old["classes"][name]
        displacement = previous["radial_center_bohr"] - median
        amplitude = np.sqrt(previous["P_hartree2"]) * np.exp(-2.0 * old_beta * displacement**2)
        slope = 4.0 * old_beta * displacement
        a.append(amplitude)
        b.append(amplitude * slope)
        c.append(0.5 * amplitude * slope**2)
    initial = np.asarray(a + b + c + [2.0 * old_beta])

    def residual(parameters: np.ndarray) -> np.ndarray:
        parts = []
        for group, weight in (
            (indexed, INDEXED_GROUP_WEIGHT),
            (harmonic, HARMONIC_GRADIENT_GROUP_WEIGHT),
        ):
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
            parts.append(np.sqrt(HARMONIC_CURVATURE_GROUP_WEIGHT) * stretches / (
                CURVATURE_SCALE * np.sqrt(len(harmonic) * max(len(stretches), 1))
            ))
        parts.append(np.sqrt(SHAPE_REGULARIZATION) * parameters[count:3 * count])
        return np.concatenate(parts)

    lower = np.r_[np.zeros(count), np.full(2 * count, -1.0), 0.1]
    upper = np.r_[np.full(count, 0.5), np.full(2 * count, 1.0), 8.0]
    fit = least_squares(
        residual, initial, bounds=(lower, upper),
        max_nfev=180, ftol=1.0e-8, xtol=1.0e-8, gtol=1.0e-8,
    )
    splits = {
        split: score([case for case in cases if case["split"] == split], fit.x, gap_model)
        for split in ("train_geometry", "train", "validation", "external_validation")
    }
    report = {
        "schema": "matrix.localized_gfn2_lcb26_geminal_fit.v2",
        "fit_data": str(DATA.relative_to(ROOT)),
        "previous_fit": str(PREVIOUS.relative_to(ROOT)),
        "energy_per_bond": "-exp[-2 beta x^2] (a+b*x+c*x^2)^2 / (2 Delta_class(R)); x=R-Rmedian",
        "gap_interpolation": old["gap_interpolation"],
        "fit_objective": {
            "indexed_geometry_gradient_group_weight": INDEXED_GROUP_WEIGHT,
            "mp2_harmonic_gradient_group_weight": HARMONIC_GRADIENT_GROUP_WEIGHT,
            "mp2_harmonic_stretch_curvature_group_weight": HARMONIC_CURVATURE_GROUP_WEIGHT,
            "gradient_scale_hartree_per_bohr": GRADIENT_SCALE,
            "curvature_scale_hartree_per_bohr2": CURVATURE_SCALE,
            "shape_regularization": SHAPE_REGULARIZATION,
        },
        "optimizer": {
            "success": bool(fit.success), "message": str(fit.message),
            "evaluations": int(fit.nfev), "cost": float(fit.cost),
        },
        "beta_per_bohr2": float(fit.x[-1]),
        "classes": {
            name: {
                "training_bonds": counts[name],
                "gap_at_median_hartree": float(gap_model[index, 0]),
                "median_distance_bohr": float(gap_model[index, 1]),
                "gap_log_slope_per_bohr": float(gap_model[index, 2]),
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
            "The functional form has more parameters and requires geometry-optimized held-out validation.",
            "Only H,C,N,O neutral singlets are included.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"optimizer": report["optimizer"], "scores": splits}, indent=2))


if __name__ == "__main__":
    main()
