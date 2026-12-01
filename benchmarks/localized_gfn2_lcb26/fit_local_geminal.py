"""Fit a GFN2-gap-based intrabond pair correction to LCB26 forces/curvatures."""

from __future__ import annotations

from collections import Counter
import json

import numpy as np
from scipy.optimize import least_squares

from audit_targets import ROOT


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_20261003.json"
BETA_INITIAL_PER_BOHR2 = 1.0
MINIMUM_CLASS_BONDS = 10
GRADIENT_SCALE_HARTREE_PER_BOHR = 0.005
CURVATURE_SCALE_HARTREE_PER_BOHR2 = 0.02


def _prepare_case(raw: dict, types: dict[str, int]) -> dict:
    xyz = np.asarray(raw["coordinates_angstrom"], dtype=float) * 1.8897261246257702
    bonds = [bond for bond in raw["bonds"] if bond["class"] in types]
    atoms = np.asarray([bond["atoms_zero_based"] for bond in bonds], dtype=int).reshape(-1, 2)
    classes = np.asarray([types[bond["class"]] for bond in bonds], dtype=int)
    distances = np.asarray([bond["distance_bohr"] for bond in bonds], dtype=float)
    gap = np.asarray([bond["local_gap_hartree"] for bond in bonds], dtype=float)
    delta = xyz[atoms[:, 0]] - xyz[atoms[:, 1]]
    direction = delta / distances[:, None]
    if not np.allclose(np.linalg.norm(delta, axis=1), distances, atol=1.0e-8):
        raise RuntimeError(f"stored bond geometry changed: {raw['id']}")
    return {
        "id": raw["id"],
        "split": raw["split"],
        "atom_count": len(xyz),
        "bonds": atoms,
        "classes": classes,
        "distance": distances,
        "gap": gap,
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


def _radial_values(case: dict, parameters: np.ndarray, gap_model: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(gap_model)
    strengths = parameters[:count]
    centers = parameters[count:2 * count]
    beta = float(parameters[-1])
    indices = case["classes"]
    distance = case["distance"]
    gap_reference = gap_model[indices, 0]
    reference_distance = gap_model[indices, 1]
    gap_slope = gap_model[indices, 2]
    shift = distance - centers[indices]
    exponent = -4.0 * beta * shift**2 - gap_slope * (distance - reference_distance)
    energy = -strengths[indices] * np.exp(exponent) / (2.0 * gap_reference)
    logarithmic_slope = -8.0 * beta * shift - gap_slope
    first = energy * logarithmic_slope
    second = energy * (logarithmic_slope**2 - 8.0 * beta)
    return energy, first, second


def _corrected_gradient(case: dict, first: np.ndarray) -> np.ndarray:
    gradient = case["baseline_gradient"].copy()
    atoms = case["bonds"]
    vectors = first[:, None] * case["direction"]
    np.add.at(gradient, atoms[:, 0], vectors)
    np.add.at(gradient, atoms[:, 1], -vectors)
    return gradient


def _corrected_hessian(case: dict, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    hessian = case["baseline_hessian"].copy()
    identity = np.eye(3)
    for (left, right), distance, direction, slope, curvature in zip(
        case["bonds"], case["distance"], case["direction"], first, second, strict=True
    ):
        projector = np.outer(direction, direction)
        block = curvature * projector + (slope / distance) * (identity - projector)
        l = slice(3 * left, 3 * left + 3)
        r = slice(3 * right, 3 * right + 3)
        hessian[l, l] += block
        hessian[r, r] += block
        hessian[l, r] -= block
        hessian[r, l] -= block
    return hessian


def _stretch_residuals(case: dict, hessian: np.ndarray) -> np.ndarray:
    reference = case["reference_hessian"]
    difference = hessian - reference
    values = []
    for (left, right), direction in zip(case["bonds"], case["direction"], strict=True):
        vector = np.zeros(3 * case["atom_count"])
        vector[3 * left:3 * left + 3] = direction / np.sqrt(2.0)
        vector[3 * right:3 * right + 3] = -direction / np.sqrt(2.0)
        values.append(float(vector @ difference @ vector))
    return np.asarray(values)


def _score(cases: list[dict], parameters: np.ndarray, gap_model: np.ndarray) -> dict:
    gradient_before = []
    gradient_after = []
    stretch_before = []
    stretch_after = []
    hessian_before = []
    hessian_after = []
    for case in cases:
        _, first, second = _radial_values(case, parameters, gap_model)
        gradient_before.append(float(np.sqrt(np.mean(case["baseline_gradient"] ** 2))))
        gradient_after.append(float(np.sqrt(np.mean(_corrected_gradient(case, first) ** 2))))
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
    training_raw = [case for case in data["cases"] if case["split"] in {"train_geometry", "train"}]
    counts = Counter(bond["class"] for case in training_raw for bond in case["bonds"])
    selected = tuple(sorted(kind for kind, count in counts.items() if count >= MINIMUM_CLASS_BONDS))
    types = {kind: index for index, kind in enumerate(selected)}
    gap_model = []
    for kind in selected:
        bonds = [bond for case in training_raw for bond in case["bonds"] if bond["class"] == kind]
        distance = np.asarray([bond["distance_bohr"] for bond in bonds])
        log_gap = np.log([bond["local_gap_hartree"] for bond in bonds])
        reference_distance = float(np.median(distance))
        slope = float(np.clip(np.polyfit(distance - reference_distance, log_gap, 1)[0], -2.0, 2.0))
        reference_gap = float(np.exp(np.mean(log_gap - slope * (distance - reference_distance))))
        gap_model.append((reference_gap, reference_distance, slope))
    gap_model = np.asarray(gap_model, dtype=float)
    cases = [_prepare_case(raw, types) for raw in data["cases"]]
    geometry_training = [case for case in cases if case["split"] in {"train_geometry", "train"}]
    harmonic_training = [case for case in cases if case["split"] == "train"]
    count = len(types)

    def residual(parameters: np.ndarray) -> np.ndarray:
        parts = []
        for case in geometry_training:
            _, first, _ = _radial_values(case, parameters, gap_model)
            gradient = _corrected_gradient(case, first)
            parts.append(gradient.ravel() / (
                GRADIENT_SCALE_HARTREE_PER_BOHR
                * np.sqrt(len(geometry_training) * gradient.size)
            ))
        for case in harmonic_training:
            _, first, second = _radial_values(case, parameters, gap_model)
            hessian = _corrected_hessian(case, first, second)
            stretches = _stretch_residuals(case, hessian)
            parts.append(stretches / (
                CURVATURE_SCALE_HARTREE_PER_BOHR2
                * np.sqrt(len(harmonic_training) * max(len(stretches), 1))
            ))
        return np.concatenate(parts)

    centers = gap_model[:, 1]
    initial = np.concatenate((np.full(count, 0.002), centers, [BETA_INITIAL_PER_BOHR2]))
    lower = np.concatenate((np.zeros(count), centers - 0.5, [0.1]))
    upper = np.concatenate((np.full(count, 0.2), centers + 0.5, [4.0]))
    fit = least_squares(
        residual, initial, bounds=(lower, upper),
        max_nfev=180, ftol=1.0e-8, xtol=1.0e-8, gtol=1.0e-8,
    )
    parameters = fit.x
    splits = {
        split: _score([case for case in cases if case["split"] == split], parameters, gap_model)
        for split in ("train_geometry", "train", "validation", "external_validation")
    }
    report = {
        "schema": "matrix.localized_gfn2_lcb26_geminal_fit.v1",
        "fit_data": str(DATA.relative_to(ROOT)),
        "method": "complete GFN2 plus intrabond pair correction; GFN2 local 2x2 gaps interpolated by element-pair/order class and bond length",
        "energy_per_bond": "-P_class exp[-4 beta (R-Rc_class)^2] / (2 Delta_class(R))",
        "gap_interpolation": "Delta_class(R)=Delta0_class exp[slope_class (R-Rmedian_class)]",
        "excluded_sparse_class_minimum_observations": MINIMUM_CLASS_BONDS,
        "excluded_classes": {kind: value for kind, value in counts.items() if kind not in types},
        "fit_objective": {
            "geometry": "mean normalized Cartesian gradient RMS at LCB26 reference geometries",
            "force_constant": "mean normalized bond-stretch projected Cartesian Hessian residual at MP2 geometries",
            "gradient_scale_hartree_per_bohr": GRADIENT_SCALE_HARTREE_PER_BOHR,
            "curvature_scale_hartree_per_bohr2": CURVATURE_SCALE_HARTREE_PER_BOHR2,
        },
        "optimizer": {
            "success": bool(fit.success), "message": str(fit.message),
            "evaluations": int(fit.nfev), "cost": float(fit.cost),
        },
        "beta_per_bohr2": float(parameters[-1]),
        "classes": {
            kind: {
                "training_bonds": counts[kind],
                "gap_at_median_hartree": float(gap_model[index, 0]),
                "median_distance_bohr": float(gap_model[index, 1]),
                "gap_log_slope_per_bohr": float(gap_model[index, 2]),
                "coupling_amplitude_hartree": float(np.sqrt(parameters[index])),
                "P_hartree2": float(parameters[index]),
                "radial_center_bohr": float(parameters[count + index]),
            }
            for kind, index in types.items()
        },
        "scores": splits,
        "limitations": [
            "The gap is a GFN2-derived class interpolant, not the self-consistent local orbital gap at every new geometry.",
            "The fit scores forces at reference geometries and bond-stretch projected curvatures; held-out optimized geometries are reported separately.",
            "Only H,C,N,O neutral singlets are used for calibration.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"optimizer": report["optimizer"], "scores": splits}, indent=2))


if __name__ == "__main__":
    main()
