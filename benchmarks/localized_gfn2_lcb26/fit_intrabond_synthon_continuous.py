"""Fit one continuous intrabond pair model using ORACLE synthon descriptors."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import least_squares

from matrix_chem.pl1_model import covalent_gaussian_center

from audit_targets import ROOT
from fit_local_geminal import (
    DATA,
    _corrected_gradient,
    _corrected_hessian,
    _stretch_residuals,
)


REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_synthon_fit_20261003.json"
ANGSTROM_TO_BOHR = 1.8897261246257702
ORDER_DECAY_BOHR = 0.30 * ANGSTROM_TO_BOHR
ATOMIC_NUMBER = {"H": 1, "C": 6, "N": 7, "O": 8}
ELECTRONEGATIVITY = {"H": 2.20, "C": 2.55, "N": 3.04, "O": 3.44}
GRADIENT_SCALE = 0.005
CURVATURE_SCALE = 0.02
INDEXED_WEIGHT = 0.25
HARMONIC_GRADIENT_WEIGHT = 1.0
HARMONIC_CURVATURE_WEIGHT = 0.5
COEFFICIENT_REGULARIZATION = 0.002
NAMES = (
    "a0", "a_order", "a_chi_mean", "a_chi_difference", "a_orbital_polarization",
    "a_synthon_charge_difference", "a_synthon_delocalization_mean",
    "a_synthon_pi_mean", "a_synthon_strain_mean",
    "b0", "b_order", "b_chi_difference", "b_synthon_pi_mean",
    "c_radial", "beta_per_bohr2", "gap_log_slope_per_bohr",
)


def _prepare(raw: dict) -> dict:
    xyz = np.asarray(raw["coordinates_angstrom"], dtype=float) * ANGSTROM_TO_BOHR
    bonds = raw["bonds"]
    atoms = np.asarray([bond["atoms_zero_based"] for bond in bonds], dtype=int).reshape(-1, 2)
    distance = np.asarray([bond["distance_bohr"] for bond in bonds])
    order = np.asarray([bond["pauling_order"] for bond in bonds])
    local_gap = np.asarray([bond["local_gap_hartree"] for bond in bonds])
    polarization = np.asarray([
        bond["bonding_coefficient_weight_difference"] for bond in bonds
    ])
    delta = xyz[atoms[:, 0]] - xyz[atoms[:, 1]]
    if not np.allclose(np.linalg.norm(delta, axis=1), distance, atol=1.0e-8):
        raise RuntimeError(f"stored bond geometry changed: {raw['id']}")
    direction = delta / distance[:, None]
    features = []
    centers = []
    for bond in bonds:
        left, right = bond["atoms_zero_based"]
        symbol_a, symbol_b = raw["symbols"][left], raw["symbols"][right]
        chi_a, chi_b = ELECTRONEGATIVITY[symbol_a], ELECTRONEGATIVITY[symbol_b]
        synthon_a = raw["atomic_synthons"][left]
        synthon_b = raw["atomic_synthons"][right]
        features.append((
            0.5 * (chi_a + chi_b) - 2.7,
            abs(chi_a - chi_b),
            abs(synthon_a["charge"] - synthon_b["charge"]),
            0.5 * (synthon_a["delocalization"] + synthon_b["delocalization"]) - 1.0,
            0.5 * (synthon_a["pi_index"] + synthon_b["pi_index"]),
            0.5 * (synthon_a["strain"] + synthon_b["strain"]),
        ))
        centers.append(covalent_gaussian_center(
            ATOMIC_NUMBER[symbol_a], ATOMIC_NUMBER[symbol_b], bond["pauling_order"]
        ) * ANGSTROM_TO_BOHR)
    return {
        "id": raw["id"],
        "split": raw["split"],
        "atom_count": len(xyz),
        "bonds": atoms,
        "distance": distance,
        "reference_distance": distance.copy(),
        "order": order,
        "gap": local_gap,
        "polarization": polarization,
        "synthon_features": np.asarray(features, dtype=float).reshape(-1, 6),
        "center": np.asarray(centers),
        "direction": direction,
        "baseline_gradient": np.asarray(raw["gfn2_gradient_hartree_per_bohr"], dtype=float),
        "baseline_hessian": (
            np.asarray(raw["gfn2_hessian_hartree_per_bohr2"], dtype=float)
            if "gfn2_hessian_hartree_per_bohr2" in raw else None
        ),
        "reference_hessian": (
            np.asarray(raw["reference_hessian_hartree_per_bohr2"], dtype=float)
            if "reference_hessian_hartree_per_bohr2" in raw else None
        ),
    }


def radial_values(
    case: dict, parameters: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    (a0, a_order, a_chi_mean, a_chi_diff, a_orbital, a_charge,
     a_delocalization, a_pi, a_strain, b0, b_order, b_chi_diff, b_pi,
     c_radial, beta, gap_slope) = parameters
    order = case["order"]
    order_delta = order - 1.0
    order_first = -order / ORDER_DECAY_BOHR
    order_second = order / ORDER_DECAY_BOHR**2
    chi_mean, chi_diff, charge_diff, delocalization, pi, strain = (
        case["synthon_features"].T
    )
    polarization = case["polarization"] - 0.05
    x = case["distance"] - case["center"]
    amplitude = (
        a0 + a_order * order_delta + a_chi_mean * chi_mean
        + a_chi_diff * chi_diff + a_orbital * polarization
        + a_charge * charge_diff + a_delocalization * delocalization
        + a_pi * pi + a_strain * strain
    )
    slope = b0 + b_order * order_delta + b_chi_diff * chi_diff + b_pi * pi
    polynomial = amplitude + x * slope + c_radial * x**2
    polynomial_first = a_order * order_first + slope + x * b_order * order_first + 2.0 * c_radial * x
    polynomial_second = (
        a_order * order_second + 2.0 * b_order * order_first
        + x * b_order * order_second + 2.0 * c_radial
    )
    envelope = np.exp(-beta * x**2)
    q = envelope * polynomial
    dq = envelope * (polynomial_first - 2.0 * beta * x * polynomial)
    d2q = envelope * (
        polynomial_second - 4.0 * beta * x * polynomial_first
        + (4.0 * beta**2 * x**2 - 2.0 * beta) * polynomial
    )
    inverse_gap = np.exp(
        -gap_slope * (case["distance"] - case["reference_distance"])
    ) / case["gap"]
    energy = -0.5 * inverse_gap * q**2
    first = -inverse_gap * (q * dq - 0.5 * gap_slope * q**2)
    second = -inverse_gap * (
        dq**2 + q * d2q - 2.0 * gap_slope * q * dq
        + 0.5 * gap_slope**2 * q**2
    )
    return energy, first, second


def _score(cases: list[dict], parameters: np.ndarray) -> dict:
    gradients_before = []
    gradients_after = []
    stretches_before = []
    stretches_after = []
    hessians_before = []
    hessians_after = []
    for case in cases:
        _, first, second = radial_values(case, parameters)
        gradients_before.append(float(np.sqrt(np.mean(case["baseline_gradient"] ** 2))))
        gradients_after.append(float(np.sqrt(np.mean(
            _corrected_gradient(case, first) ** 2
        ))))
        if case["baseline_hessian"] is not None:
            corrected = _corrected_hessian(case, first, second)
            stretches_before.extend(_stretch_residuals(case, case["baseline_hessian"]))
            stretches_after.extend(_stretch_residuals(case, corrected))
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
            float(np.sqrt(np.mean(np.square(stretches_before)))) if stretches_before else None
        ),
        "stretch_curvature_rms_after_hartree_per_bohr2": (
            float(np.sqrt(np.mean(np.square(stretches_after)))) if stretches_after else None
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
    cases = [_prepare(raw) for raw in data["cases"]]
    indexed = [case for case in cases if case["split"] == "train_geometry"]
    harmonic = [case for case in cases if case["split"] == "train"]
    initial = np.asarray([
        0.15, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0,
    ])

    def residual(parameters: np.ndarray) -> np.ndarray:
        parts = []
        for group, weight in ((indexed, INDEXED_WEIGHT),
                              (harmonic, HARMONIC_GRADIENT_WEIGHT)):
            for case in group:
                _, first, _ = radial_values(case, parameters)
                gradient = _corrected_gradient(case, first)
                parts.append(np.sqrt(weight) * gradient.ravel() / (
                    GRADIENT_SCALE * np.sqrt(len(group) * gradient.size)
                ))
        for case in harmonic:
            _, first, second = radial_values(case, parameters)
            hessian = _corrected_hessian(case, first, second)
            stretches = _stretch_residuals(case, hessian)
            parts.append(np.sqrt(HARMONIC_CURVATURE_WEIGHT) * stretches / (
                CURVATURE_SCALE * np.sqrt(len(harmonic) * max(len(stretches), 1))
            ))
        parts.append(np.sqrt(COEFFICIENT_REGULARIZATION) * parameters[:14])
        return np.concatenate(parts)

    lower = np.r_[np.full(14, -1.0), 0.1, -3.0]
    upper = np.r_[np.full(14, 1.0), 8.0, 0.0]
    fit = least_squares(
        residual, initial, bounds=(lower, upper),
        max_nfev=180, ftol=1.0e-8, xtol=1.0e-8, gtol=1.0e-8,
    )
    scores = {
        split: _score([case for case in cases if case["split"] == split], fit.x)
        for split in ("train_geometry", "train", "validation", "external_validation")
    }
    report = {
        "schema": "matrix.localized_gfn2_lcb26_intrabond_synthon_fit.v1",
        "fit_data": str(DATA.relative_to(ROOT)),
        "adjustable_correction_parameters": len(NAMES),
        "no_element_pair_or_bond_order_classes": True,
        "energy_per_bond": "-exp[-2 beta (R-R0)^2] P(B,PaulingChi,p,atomic_synthons,R-R0)^2/[2 Delta_ref exp(s_gap*(R-Rref))]",
        "bond_order_definition": "ORACLE Pauling B(R), dB/dR=-B/(0.30 angstrom)",
        "radial_center_definition": "Pyykko single/double/triple radii interpolated at the reference Pauling bond order; frozen during local optimization",
        "gap_definition": "local two-level generalized GFN2 Fock/overlap gap at the reference geometry; one shared fitted logarithmic radial slope",
        "synthon_definition": data["atomic_synthon_definition"],
        "frozen_descriptors_during_geometry_optimization": [
            "bonding orbital polarization", "atomic synthons", "radial center",
            "reference local gap",
        ],
        "electronegativity_values_pauling": ELECTRONEGATIVITY,
        "coefficient_names": NAMES,
        "coefficients": fit.x.tolist(),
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
        "scores": scores,
        "limitations": [
            "The local gap and synthon descriptors require one reference electronic and topology evaluation.",
            "Frozen electronic/synthon descriptors omit their geometry response in subsequent steps.",
            "Only H,C,N,O neutral singlets are included.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"optimizer": report["optimizer"], "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
