"""Fit a five-parameter intrabond correction anchored to true local ERIs.

The local Taylor continuation of the measured ERI is experimental. This
benchmark does not change the GFN2 production path or claim analytic orbital
response derivatives.
"""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import least_squares

from audit_targets import ROOT
from fit_intrabond_atomic_morse import _prepare_atomic
from fit_intrabond_synthon_continuous import (
    CURVATURE_SCALE,
    GRADIENT_SCALE,
    HARMONIC_CURVATURE_WEIGHT,
)
from fit_local_geminal import (
    DATA,
    _corrected_gradient,
    _corrected_hessian,
    _stretch_residuals,
)


ERI_DATA = ROOT / "docs/reports/localized_gfn2_lcb26_true_bond_eri_audit_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_fit_20261003.json"
NAMES = ("scale_H", "scale_C", "scale_N", "scale_O", "gap_log_slope_per_bohr")


def _prepare(raw: dict, eri_case: dict) -> dict:
    case = _prepare_atomic(raw)
    if len(raw["bonds"]) != len(eri_case["bonds"]):
        raise RuntimeError(f"bond count differs in ERI audit: {raw['id']}")
    for original, measured in zip(raw["bonds"], eri_case["bonds"], strict=True):
        if original["atoms_zero_based"] != measured["atoms_zero_based"]:
            raise RuntimeError(f"bond order differs in ERI audit: {raw['id']}")
        if abs(original["local_gap_hartree"] - measured["local_gap_hartree"]) > 1e-9:
            raise RuntimeError(f"local gap differs in ERI audit: {raw['id']}")
    k = np.asarray([bond["eri_ia_ia_hartree"] for bond in eri_case["bonds"]])
    kp = np.asarray([
        bond["frozen_eri_radial_derivative_hartree_per_bohr"]
        for bond in eri_case["bonds"]
    ])
    kpp = np.asarray([
        bond["frozen_eri_radial_curvature_hartree_per_bohr2"]
        for bond in eri_case["bonds"]
    ])
    case["eri"] = k
    case["eri_log_slope"] = kp / k
    case["eri_log_curvature"] = kpp / k - (kp / k) ** 2
    return case


def radial_values(case: dict, parameters: np.ndarray):
    scales = parameters[:4]
    gap_slope = parameters[4]
    bond_scale = np.sqrt(
        scales[case["left_element"]] * scales[case["right_element"]]
    )
    x = case["distance"] - case["reference_distance"]
    a = 2 * case["eri_log_slope"] - gap_slope
    b = case["eri_log_curvature"]
    energy = (-0.5 * bond_scale * case["eri"] ** 2 / case["gap"]
              * np.exp(a * x + b * x * x))
    log_first = a + 2 * b * x
    first = energy * log_first
    second = energy * (log_first * log_first + 2 * b)
    return energy, first, second


def _score(cases: list[dict], parameters: np.ndarray, radial_model=radial_values) -> dict:
    before_gradient = []
    after_gradient = []
    before_stretch = []
    after_stretch = []
    for case in cases:
        _, first, second = radial_model(case, parameters)
        before_gradient.append(float(np.sqrt(np.mean(case["baseline_gradient"] ** 2))))
        after_gradient.append(float(np.sqrt(np.mean(
            _corrected_gradient(case, first) ** 2
        ))))
        if case["baseline_hessian"] is not None:
            before_stretch.extend(_stretch_residuals(case, case["baseline_hessian"]))
            after_stretch.extend(_stretch_residuals(
                case, _corrected_hessian(case, first, second)
            ))
    return {
        "cases": len(cases),
        "mean_gradient_rms_before_hartree_per_bohr": float(np.mean(before_gradient)),
        "mean_gradient_rms_after_hartree_per_bohr": float(np.mean(after_gradient)),
        "stretch_curvature_rms_before_hartree_per_bohr2": float(
            np.sqrt(np.mean(np.square(before_stretch)))
        ) if before_stretch else None,
        "stretch_curvature_rms_after_hartree_per_bohr2": float(
            np.sqrt(np.mean(np.square(after_stretch)))
        ) if after_stretch else None,
    }


def main() -> None:
    data = json.loads(DATA.read_text())
    measurements = json.loads(ERI_DATA.read_text())
    eri_by_id = {case["id"]: case for case in measurements["cases"]}
    cases = [_prepare(raw, eri_by_id[raw["id"]]) for raw in data["cases"]
             if raw["id"] in eri_by_id and raw["split"] != "diagnostic"]
    train = [case for case in cases if case["split"] == "train"]
    if len(train) != 11:
        raise RuntimeError("the LCB26 fit split changed")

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
        values.append(0.03 * parameters[:4])
        values.append(np.asarray([0.02 * (parameters[4] + 1.2)]))
        return np.concatenate(values)

    initial = np.r_[np.full(4, 0.08), -1.2]
    lower = np.r_[np.zeros(4), -3.0]
    upper = np.r_[np.full(4, 2.0), 0.0]
    fit = least_squares(residual, initial, bounds=(lower, upper),
                        max_nfev=200, ftol=1e-9, xtol=1e-9, gtol=1e-9)
    report = {
        "schema": "matrix.localized_gfn2_true_eri_fit.v1",
        "fit_data": str(DATA.relative_to(ROOT)),
        "eri_data": str(ERI_DATA.relative_to(ROOT)),
        "model": "GFN2 plus -0.5 sqrt(lambda_A lambda_B) K(R)^2 / Delta(R)",
        "eri_continuation": "log K(R)=log K_ref+(K'/K)_ref x+0.5[(K''/K)-(K'/K)^2]_ref x^2; reference ERI slopes use frozen bond orbitals renormalized at shifted geometry",
        "gap_continuation": "Delta(R)=Delta_ref exp(g x), one fitted shared g",
        "parameters": dict(zip(NAMES, fit.x.tolist(), strict=True)),
        "adjustable_parameters": len(NAMES),
        "train_cases": [case["id"] for case in train],
        "optimizer": {"success": bool(fit.success), "message": str(fit.message),
                      "evaluations": int(fit.nfev), "cost": float(fit.cost)},
        "scores": {split: _score([case for case in cases if case["split"] == split], fit.x)
                   for split in ("train", "validation", "external_validation")},
        "selection_status": "rejected: held-out gradient RMS worsens and fitted gap slope reaches its bound; no optimized-geometry validation",
        "limitations": [
            "Only 11 harmonic training cases; no indexed geometry training cases have true ERI anchors.",
            "The ERI is exact at reference but its radial continuation freezes orbital coefficients and exponents.",
            "The gap derivative is fitted rather than an analytic GFN2 orbital response.",
            "Only neutral singlet H,C,N,O systems near the reference geometry.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"parameters": report["parameters"], "scores": report["scores"]}, indent=2))


if __name__ == "__main__":
    main()
