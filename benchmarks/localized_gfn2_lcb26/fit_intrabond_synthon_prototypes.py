"""Fit intrabond coupling values on explicit synthon prototypes."""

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
    _prepare,
)
from fit_local_geminal import DATA, _corrected_gradient, _corrected_hessian, _stretch_residuals


REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_prototypes_fit_20261003.json"
# These are training-set bonds, identified by molecule and zero-based atom pair.
PROTOTYPES = (
    ("water", (0, 1)),
    ("ammonia", (0, 1)),
    ("methane", (0, 1)),
    ("ethane", (0, 1)),
    ("ethene", (0, 1)),
    ("acetylene", (1, 2)),
    ("formaldehyde", (0, 1)),
    ("formamide", (0, 2)),
    ("acetic_acid", (1, 6)),
    ("furan", (0, 1)),
    ("benzene", (0, 1)),
    ("formamide", (0, 3)),
)
# Fixed physical descriptor scales; no fitted metric or class-based routing.
SCALES = np.asarray((0.6, 0.2, 0.5, 0.5, 0.5, 0.8, 0.7, 0.4))


def _descriptors(case: dict) -> np.ndarray:
    return np.column_stack((case["order"], case["polarization"], case["synthon_features"]))


def _prototypes(raw_cases: list[dict]) -> tuple[np.ndarray, list[dict]]:
    by_id = {raw["id"].split(":")[-1]: raw for raw in raw_cases if raw["split"] == "train"}
    vectors = []
    definitions = []
    for name, pair in PROTOTYPES:
        raw = by_id[name]
        index = next(i for i, bond in enumerate(raw["bonds"])
                     if tuple(bond["atoms_zero_based"]) == pair)
        vector = _descriptors(_prepare(raw))[index]
        vectors.append(vector)
        definitions.append({"case_id": raw["id"], "atoms_zero_based": pair,
                            "descriptor": vector.tolist()})
    return np.asarray(vectors), definitions


def _gaussian_weights(descriptors: np.ndarray, prototype_vectors: np.ndarray) -> np.ndarray:
    differences = (descriptors[:, None, :] - prototype_vectors[None, :, :]) / SCALES
    score = -0.5 * np.sum(differences**2, axis=2)
    score -= np.max(score, axis=1, keepdims=True)
    weight = np.exp(score)
    return weight / np.sum(weight, axis=1, keepdims=True)


def _weights(case: dict, prototype_vectors: np.ndarray,
             cardinal_transform: np.ndarray) -> np.ndarray:
    return _gaussian_weights(_descriptors(case), prototype_vectors) @ cardinal_transform


def radial_values(case: dict, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(PROTOTYPES)
    amplitudes = parameters[:n]
    slopes = parameters[n:2*n]
    curvature, beta, gap_slope = parameters[2*n:]
    amplitude = case["prototype_weights"] @ amplitudes
    slope = case["prototype_weights"] @ slopes
    x = case["distance"] - case["center"]
    polynomial = amplitude + slope * x + curvature * x**2
    polynomial_first = slope + 2.0 * curvature * x
    polynomial_second = 2.0 * curvature
    envelope = np.exp(-beta * x**2)
    q = envelope * polynomial
    dq = envelope * (polynomial_first - 2.0 * beta * x * polynomial)
    d2q = envelope * (polynomial_second - 4.0 * beta * x * polynomial_first
                      + (4.0 * beta**2 * x**2 - 2.0 * beta) * polynomial)
    inverse_gap = np.exp(-gap_slope * (case["distance"] - case["reference_distance"])) / case["gap"]
    energy = -0.5 * inverse_gap * q**2
    first = -inverse_gap * (q * dq - 0.5 * gap_slope * q**2)
    second = -inverse_gap * (dq**2 + q * d2q - 2.0 * gap_slope * q * dq
                             + 0.5 * gap_slope**2 * q**2)
    return energy, first, second


def _score(cases: list[dict], parameters: np.ndarray) -> dict:
    gradients_before = []
    gradients_after = []
    hessians_before = []
    hessians_after = []
    for case in cases:
        _, first, second = radial_values(case, parameters)
        gradients_before.append(float(np.sqrt(np.mean(case["baseline_gradient"]**2))))
        gradients_after.append(float(np.sqrt(np.mean(_corrected_gradient(case, first)**2))))
        if case["baseline_hessian"] is not None:
            hessians_before.append(float(np.sqrt(np.mean(
                (case["baseline_hessian"] - case["reference_hessian"])**2))))
            hessians_after.append(float(np.sqrt(np.mean(
                (_corrected_hessian(case, first, second) - case["reference_hessian"])**2))))
    return {"cases": len(cases),
            "mean_gradient_rms_before_hartree_per_bohr": float(np.mean(gradients_before)),
            "mean_gradient_rms_after_hartree_per_bohr": float(np.mean(gradients_after)),
            "mean_cartesian_hessian_rms_before_hartree_per_bohr2":
                float(np.mean(hessians_before)) if hessians_before else None,
            "mean_cartesian_hessian_rms_after_hartree_per_bohr2":
                float(np.mean(hessians_after)) if hessians_after else None}


def main() -> None:
    data = json.loads(DATA.read_text())
    prototype_vectors, definitions = _prototypes(data["cases"])
    cardinal_transform = np.linalg.inv(_gaussian_weights(prototype_vectors, prototype_vectors))
    cases = [_prepare(raw) for raw in data["cases"]]
    for case in cases:
        case["prototype_weights"] = _weights(case, prototype_vectors, cardinal_transform)
    indexed = [case for case in cases if case["split"] == "train_geometry"]
    harmonic = [case for case in cases if case["split"] == "train"]
    initial = np.r_[np.full(len(PROTOTYPES), 0.15),
                    np.zeros(len(PROTOTYPES)), 0.0, 1.0, -1.0]

    def residual(parameters: np.ndarray) -> np.ndarray:
        parts = []
        for group, weight in ((indexed, INDEXED_WEIGHT), (harmonic, HARMONIC_GRADIENT_WEIGHT)):
            for case in group:
                _, first, _ = radial_values(case, parameters)
                gradient = _corrected_gradient(case, first)
                parts.append(np.sqrt(weight) * gradient.ravel() /
                             (GRADIENT_SCALE * np.sqrt(len(group) * gradient.size)))
        for case in harmonic:
            _, first, second = radial_values(case, parameters)
            stretches = _stretch_residuals(case, _corrected_hessian(case, first, second))
            parts.append(np.sqrt(HARMONIC_CURVATURE_WEIGHT) * stretches /
                         (CURVATURE_SCALE * np.sqrt(len(harmonic) * max(len(stretches), 1))))
        parts.append(np.sqrt(COEFFICIENT_REGULARIZATION) * parameters[:2*len(PROTOTYPES) + 1])
        return np.concatenate(parts)

    lower = np.r_[np.full(2*len(PROTOTYPES) + 1, -1.0), 0.1, -3.0]
    upper = np.r_[np.full(2*len(PROTOTYPES) + 1, 1.0), 8.0, 0.0]
    fit = least_squares(residual, initial, bounds=(lower, upper), max_nfev=180,
                        ftol=1e-8, xtol=1e-8, gtol=1e-8)
    scores = {split: _score([case for case in cases if case["split"] == split], fit.x)
              for split in ("train_geometry", "train", "validation", "external_validation")}
    report = {
        "schema": "matrix.localized_gfn2_lcb26_intrabond_prototypes_fit.v3",
        "fit_data": str(DATA.relative_to(ROOT)),
        "model": "GFN2 reference plus intrabond -K(R)^2/[2 Delta(R)]",
        "prototype_definitions": definitions,
        "descriptor_order": ["Pauling_bond_order", "bonding_orbital_polarization", "chi_mean_minus_2.7",
                             "chi_difference", "synthon_charge_difference", "synthon_delocalization_mean_minus_1",
                             "synthon_pi_mean", "synthon_strain_mean"],
        "descriptor_scales": SCALES.tolist(),
        "interpolation": "cardinal Gaussian interpolation: normalized kernel weights times inverse prototype kernel matrix; frozen at reference geometry",
        "prototype_kernel_condition_number": float(np.linalg.cond(
            _gaussian_weights(prototype_vectors, prototype_vectors))),
        "coefficient_names": [f"K_{name}_{a}_{b}" for name, (a, b) in PROTOTYPES]
                             + [f"slope_{name}_{a}_{b}" for name, (a, b) in PROTOTYPES]
                             + ["radial_curvature", "beta_per_bohr2", "gap_log_slope_per_bohr"],
        "coefficients": fit.x.tolist(),
        "adjustable_correction_parameters": len(fit.x),
        "fit_objective": {
            "indexed_gradient_group_weight": INDEXED_WEIGHT,
            "harmonic_gradient_group_weight": HARMONIC_GRADIENT_WEIGHT,
            "harmonic_curvature_group_weight": HARMONIC_CURVATURE_WEIGHT,
            "gradient_scale_hartree_per_bohr": GRADIENT_SCALE,
            "curvature_scale_hartree_per_bohr2": CURVATURE_SCALE,
            "coefficient_regularization": COEFFICIENT_REGULARIZATION,
            "bounds_prototype_values_slopes_curvature": [-1.0, 1.0],
            "bounds_beta_per_bohr2": [0.1, 8.0],
            "bounds_gap_log_slope_per_bohr": [-3.0, 0.0],
        },
        "selection_status": "experimental; held-out bond MAE remains worse than v2",
        "optimizer": {"success": bool(fit.success), "message": str(fit.message),
                      "evaluations": int(fit.nfev), "cost": float(fit.cost)},
        "scores": scores,
        "limitations": ["The GFN2 wavefunction and nonlocal terms are unchanged.",
                        "Synthon, orbital, and gap responses are frozen after reference evaluation.",
                        "Held-out cases informed the choice of the radial parameterization; they are not blind validation.",
                        "The model is calibrated only on H,C,N,O neutral singlets."],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"optimizer": report["optimizer"], "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
