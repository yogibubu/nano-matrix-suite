"""Fit and predict geometries with a geometry-current local ERI correction.

The baseline fits four nonnegative atomic amplitudes; --radial-fit adds four
continuous atomic slopes. All GFN2 states, local gaps, Gaussian ERIs, and their
responses are recomputed at each geometry.
Validation starts from the original LCB26 source structures; MP2 target
coordinates are read only for scoring the finished optimizations.
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
from scipy.optimize import least_squares, minimize

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.workflows import harmonic_analysis

from audit_targets import ROOT
from certify_true_eri_orbital_response import DATA, DIAGNOSTIC_SCF, _analytic_case, _prepare_analytic
from collect_bond_fit_data import _case


INDEX = ROOT / "data/lcb26/enriched/index.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_geometry_current_fit_validation_20261003.json"
RADIAL_REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_geometry_current_radial_fit_validation_20261003.json"
ELEMENTS = ("H", "C", "N", "O")
GRADIENT_SCALE = 0.005
MAX_OPT_ITER = 150
RADIAL_CENTER_BOHR = 2.0
MASS_AMU = {"H": 1.00784, "C": 12.011, "N": 14.007, "O": 15.999}


def _bond_mae(reference, optimized, bonds):
    indices = np.asarray([row["atoms_zero_based"] for row in bonds], dtype=int)
    left = indices[:, 0]
    right = indices[:, 1]
    reference_distances = np.linalg.norm(reference[left] - reference[right], axis=1)
    optimized_distances = np.linalg.norm(optimized[left] - optimized[right], axis=1)
    return float(np.mean(np.abs(optimized_distances - reference_distances)))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _channels(raw):
    context = _prepare_analytic(raw)
    coordinates = np.asarray(raw["coordinates_angstrom"], dtype=float)
    expected = tuple(tuple(row["atoms_zero_based"]) for row in raw["bonds"])
    observed = tuple(tuple(row) for row in context["bonds"])
    if expected != observed:
        raise RuntimeError(f"bond topology changed at {raw['id']}: {expected} != {observed}")
    channels = []
    for bond in expected:
        energy = None
        gradient = np.zeros_like(coordinates)
        for atom in range(len(coordinates)):
            for component in range(3):
                direction = np.zeros_like(coordinates)
                direction[atom, component] = 1.0
                measured = _analytic_case(
                    raw, bond, direction, prepared=context
                )
                coupling = measured["coupling_hartree"]
                gap = measured["gap_hartree"]
                if gap <= 0 or not np.isfinite(gap):
                    raise RuntimeError(f"invalid local gap at {raw['id']}: {bond}")
                current = -0.5 * coupling**2 / gap
                if energy is None:
                    energy = current
                elif abs(energy - current) > 1e-10:
                    raise RuntimeError("inconsistent channel energy")
                coupling_derivative = measured[
                    "analytic_coupling_derivative_hartree_per_bohr"
                ]
                gap_derivative = measured[
                    "analytic_gap_derivative_hartree_per_bohr"
                ]
                gradient[atom, component] = (
                    -coupling * coupling_derivative / gap
                    + 0.5 * coupling**2 * gap_derivative / gap**2
                )
        channels.append({
            "bond": bond,
            "elements": (ELEMENTS.index(raw["symbols"][bond[0]]),
                         ELEMENTS.index(raw["symbols"][bond[1]])),
            "energy": energy,
            "gradient": gradient,
            "distance_bohr": float(np.linalg.norm(
                coordinates[bond[1]] - coordinates[bond[0]]
            ) * ANGSTROM_TO_BOHR),
        })
        displacement = coordinates[bond[1]] - coordinates[bond[0]]
        radial = displacement / np.linalg.norm(displacement)
        radial_gradient = np.zeros_like(coordinates)
        radial_gradient[bond[0]] = -radial
        radial_gradient[bond[1]] = radial
        channels[-1]["radial_gradient"] = radial_gradient
    return float(context["result"].energy_hartree), np.asarray(
        context["result"].gradient_hartree_per_bohr
    ), channels


def _combine(base_energy, base_gradient, channels, parameters, *, radial=False):
    energy = base_energy
    gradient = base_gradient.copy()
    for row in channels:
        left, right = row["elements"]
        if radial:
            slope = 0.5 * (parameters[4 + left] + parameters[4 + right])
            exponent = (0.5 * (parameters[left] + parameters[right])
                        + slope * (row["distance_bohr"] - RADIAL_CENTER_BOHR))
            amplitude = np.exp(exponent)
            channel_gradient = (
                row["gradient"] + slope * row["energy"] * row["radial_gradient"]
            )
        else:
            amplitude = np.sqrt(parameters[left] * parameters[right])
            channel_gradient = row["gradient"]
        energy += amplitude * row["energy"]
        gradient += amplitude * channel_gradient
    return energy, gradient


def _h2_case():
    distance = 0.7375312908391843
    return {
        "id": "synthetic:H2:MP2_def2_TZVP_equilibrium", "split": "train",
        "symbols": ["H", "H"], "charge": 0, "multiplicity": 1,
        "coordinates_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, distance]],
        "bonds": [{"atoms_zero_based": [0, 1],
                   "distance_bohr": distance * ANGSTROM_TO_BOHR,
                   "pauling_order": 1.0}],
    }


def _fit(train, *, radial=False):
    prepared = []
    for raw in (*train, _h2_case()):
        base_energy, base_gradient, channels = _channels(raw)
        prepared.append((raw["id"], base_energy, base_gradient, channels))
        print("prepared", raw["id"], flush=True)

    def residual(parameters):
        parts = []
        for _, base_energy, base_gradient, channels in prepared:
            _, gradient = _combine(
                base_energy, base_gradient, channels, parameters, radial=radial
            )
            parts.append(gradient.ravel() / (
                GRADIENT_SCALE * np.sqrt(len(prepared) * gradient.size)
            ))
        parts.append(0.01 * parameters)
        return np.concatenate(parts)

    initials = (
        (np.r_[np.full(4, -1.5), np.zeros(4)],
         np.r_[[0.0, -1.0, -1.0, -1.0], [-2.5, 0.0, 0.0, 0.0]])
        if radial else (np.full(4, 0.3),)
    )
    bounds = ((np.r_[np.full(4, -8.0), np.full(4, -3.0)],
               np.r_[np.full(4, 2.0), np.full(4, 3.0)])
              if radial else (0.0, 2.0))
    attempts = [least_squares(
        residual, x0=initial, bounds=bounds,
        ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=200,
    ) for initial in initials]
    fit = min(attempts, key=lambda attempt: attempt.cost)
    return fit, prepared, attempts


def _optimize(raw, parameters, start, *, radial=False):
    start = np.asarray(start, dtype=float)
    evaluations = 0

    def objective(flat):
        nonlocal evaluations
        evaluations += 1
        moved = raw | {"coordinates_angstrom": flat.reshape(-1, 3).tolist()}
        base_energy, base_gradient, channels = _channels(moved)
        energy, gradient = _combine(
            base_energy, base_gradient, channels, parameters, radial=radial
        )
        return float(energy), gradient.ravel() * ANGSTROM_TO_BOHR

    optimized = minimize(
        objective, start.ravel(), method="L-BFGS-B", jac=True,
        bounds=[(float(value - 0.3), float(value + 0.3))
                for value in start.ravel()],
        options={"maxiter": MAX_OPT_ITER, "ftol": 1e-12, "gtol": 1e-5},
    )
    xyz = optimized.x.reshape(-1, 3)
    return {
        "converged": bool(optimized.success), "message": str(optimized.message),
        "iterations": int(optimized.nit), "evaluations": evaluations,
        "active_coordinate_bounds": int(np.count_nonzero(
            np.abs(xyz - start) >= 0.3 - 1e-8
        )),
        "energy_hartree": float(optimized.fun),
        "optimized_coordinates_angstrom": xyz.tolist(),
    }


def _baseline_optimize(raw, start):
    start = np.asarray(start, dtype=float)
    calculator = GFN2Calculator(
        raw["symbols"], charge=raw["charge"],
        multiplicity=raw["multiplicity"], temperature_kelvin=0.0,
        density_solver="diagonalization", **DIAGNOSTIC_SCF,
    )
    evaluations = 0

    def objective(flat):
        nonlocal evaluations
        evaluations += 1
        result = calculator.evaluate(
            flat.reshape(-1, 3), compute_bond_orders=False,
            collect_telemetry=False,
        )
        if not result.converged:
            raise RuntimeError(f"baseline GFN2 failed: {raw['id']}")
        return (float(result.energy_hartree),
                np.asarray(result.gradient_hartree_per_bohr).ravel()
                * ANGSTROM_TO_BOHR)

    optimized = minimize(
        objective, start.ravel(), method="L-BFGS-B", jac=True,
        bounds=[(float(value - 0.3), float(value + 0.3))
                for value in start.ravel()],
        options={"maxiter": MAX_OPT_ITER, "ftol": 1e-12, "gtol": 1e-5},
    )
    xyz = optimized.x.reshape(-1, 3)
    return {
        "converged": bool(optimized.success), "message": str(optimized.message),
        "iterations": int(optimized.nit), "evaluations": evaluations,
        "active_coordinate_bounds": int(np.count_nonzero(
            np.abs(xyz - start) >= 0.3 - 1e-8
        )),
        "energy_hartree": float(optimized.fun),
        "optimized_coordinates_angstrom": xyz.tolist(),
    }


def _gradient_certificate(raw, parameters, *, radial):
    coordinates = np.asarray(raw["coordinates_angstrom"], dtype=float)
    axis = coordinates[1] - coordinates[0]
    coordinates[1] += 0.05 * axis / np.linalg.norm(axis)
    displaced = raw | {"coordinates_angstrom": coordinates.tolist()}
    base_energy, base_gradient, channels = _channels(displaced)
    _, analytic = _combine(
        base_energy, base_gradient, channels, parameters, radial=radial
    )
    numerical = np.zeros_like(analytic)
    step = 1e-4
    for atom in range(len(coordinates)):
        for component in range(3):
            values = []
            for sign in (-1, 1):
                moved = coordinates.copy()
                moved[atom, component] += sign * step / ANGSTROM_TO_BOHR
                trial = raw | {"coordinates_angstrom": moved.tolist()}
                energy, gradient, trial_channels = _channels(trial)
                values.append(_combine(
                    energy, gradient, trial_channels, parameters, radial=radial
                )[0])
            numerical[atom, component] = (values[1] - values[0]) / (2 * step)
    maximum_error = float(np.max(np.abs(analytic - numerical)))
    if maximum_error > 1e-7:
        raise RuntimeError(f"fitted analytic gradient failed: {maximum_error}")
    return {
        "id": raw["id"], "bond_displacement_angstrom": 0.05,
        "finite_difference_step_bohr": step,
        "maximum_absolute_error_hartree_per_bohr": maximum_error,
        "rms_error_hartree_per_bohr": float(np.sqrt(
            np.mean((analytic - numerical) ** 2)
        )),
    }


def _numerical_hessian(raw, coordinates, parameters, *, radial, baseline):
    coordinates = np.asarray(coordinates, dtype=float)
    hessian = np.zeros((coordinates.size, coordinates.size))
    step_bohr = 1e-3
    for coordinate in range(coordinates.size):
        gradients = []
        for sign in (-1, 1):
            moved = coordinates.copy().reshape(-1)
            moved[coordinate] += sign * step_bohr / ANGSTROM_TO_BOHR
            moved = moved.reshape(-1, 3)
            if baseline:
                calculator = GFN2Calculator(
                    raw["symbols"], charge=raw["charge"],
                    multiplicity=raw["multiplicity"],
                    temperature_kelvin=0.0,
                    density_solver="diagonalization", **DIAGNOSTIC_SCF,
                )
                result = calculator.evaluate(
                    moved, compute_bond_orders=False, collect_telemetry=False
                )
                if not result.converged:
                    raise RuntimeError("GFN2 finite-difference Hessian step failed")
                gradient = np.asarray(result.gradient_hartree_per_bohr)
            else:
                trial = raw | {"coordinates_angstrom": moved.tolist()}
                energy, gradient, channels = _channels(trial)
                _, gradient = _combine(
                    energy, gradient, channels, parameters, radial=radial
                )
            gradients.append(gradient.ravel())
        hessian[:, coordinate] = (gradients[1] - gradients[0]) / (2 * step_bohr)
    return 0.5 * (hessian + hessian.T)


def frequency_pilot():
    report = json.loads(RADIAL_REPORT.read_text())
    data = json.loads(DATA.read_text())
    target = next(row for row in data["cases"]
                  if row["id"] == "LCB26:harmonic:trans-acrolein")
    row = next(item for item in report["cases"] if item["id"] == target["id"])
    masses = np.asarray([MASS_AMU[symbol] for symbol in target["symbols"]])
    reference = np.sort(harmonic_analysis(
        np.asarray(target["reference_hessian_hartree_per_bohr2"]),
        np.asarray(target["coordinates_angstrom"]), masses,
    ).frequencies_cm1)
    parameters = np.asarray(list(report["parameters"].values()))
    outcomes = {}
    for name, baseline in (("gfn2_matched_baseline", True),
                           ("geometry_current", False)):
        coordinates = np.asarray(row[name]["optimized_coordinates_angstrom"])
        hessian = _numerical_hessian(
            target, coordinates, parameters, radial=True, baseline=baseline
        )
        frequencies = np.sort(harmonic_analysis(
            hessian, coordinates, masses
        ).frequencies_cm1)
        outcomes[name] = {
            "frequency_mae_cm1": float(np.mean(np.abs(frequencies - reference))),
            "frequency_max_absolute_error_cm1": float(np.max(
                np.abs(frequencies - reference)
            )),
            "imaginary_modes": int(np.count_nonzero(frequencies < 0)),
        }
        print("frequency", name, outcomes[name], flush=True)
    report["frequency_pilot"] = {
        "id": target["id"],
        "scope": "one previously consulted held-out molecule; Hessian by central differences of analytic gradients at each optimized geometry",
        "finite_difference_step_bohr": 1e-3,
        "methods": outcomes,
    }
    RADIAL_REPORT.write_text(json.dumps(report, indent=2) + "\n")


def baseline_only(*, radial=False):
    report_path = RADIAL_REPORT if radial else REPORT
    report = json.loads(report_path.read_text())
    option = " --radial-fit" if radial else ""
    command = "python benchmarks/localized_gfn2_lcb26/fit_validate_geometry_current_true_eri.py"
    report["reproduce_commands"] = [
        command + option, command + option + " --baseline-only",
    ]
    if radial:
        report["reproduce_commands"].append(
            command + " --radial-fit --frequency-pilot"
        )
    report["model_code_sha256"] = _sha256(ROOT / "benchmarks/localized_gfn2_lcb26/fit_validate_geometry_current_true_eri.py")
    report["response_code_sha256"] = _sha256(ROOT / "benchmarks/localized_gfn2_lcb26/certify_true_eri_orbital_response.py")
    if len(report["cases"]) != 8:
        raise RuntimeError("run all geometry-current validation cases first")
    data = json.loads(DATA.read_text())
    targets = {row["id"]: row for row in data["cases"]}
    water = targets["LCB26:harmonic:water"]
    report["fitted_gradient_certificate"] = _gradient_certificate(
        water, np.asarray(list(report["parameters"].values())), radial=radial
    )
    h2 = _h2_case()
    h2_start = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    fitted_parameters = np.asarray(list(report["parameters"].values()))
    try:
        h2_corrected = _optimize(
            h2, fitted_parameters, h2_start, radial=radial
        )
    except RuntimeError as exc:
        h2_corrected = {"converged": False, "message": str(exc)}
    h2_baseline = _baseline_optimize(h2, h2_start)
    for item in (h2_corrected, h2_baseline):
        if not item["converged"]:
            continue
        xyz = np.asarray(item["optimized_coordinates_angstrom"])
        item["bond_length_angstrom"] = float(np.linalg.norm(xyz[1] - xyz[0]))
    report["h2_equilibrium"] = {
        "mp2_def2_tzvp_target_angstrom": float(
            np.linalg.norm(np.diff(np.asarray(h2["coordinates_angstrom"]), axis=0))
        ),
        "geometry_current": h2_corrected,
        "gfn2_matched_baseline": h2_baseline,
    }
    for row in report["cases"]:
        target = targets[row["id"]]
        source = json.loads((ROOT / row["source"]).read_text())
        start = np.asarray(source["coordinates_angstrom"], dtype=float)
        baseline = _baseline_optimize(target, start)
        baseline["bond_mae_to_mp2_angstrom"] = _bond_mae(
            np.asarray(target["coordinates_angstrom"]),
            np.asarray(baseline["optimized_coordinates_angstrom"]),
            target["bonds"],
        )
        row["gfn2_matched_baseline"] = baseline
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print("baseline", row["id"], baseline["converged"],
              baseline["bond_mae_to_mp2_angstrom"], flush=True)
    for split in ("validation", "external_validation"):
        members = [row for row in report["cases"] if row["split"] == split]
        weights = np.asarray([len(targets[row["id"]]["bonds"]) for row in members])
        report[split + "_summary"] = {
            "count": len(members),
            "all_converged": all(
                row[name]["converged"] for row in members
                for name in ("geometry_current", "gfn2_matched_baseline")
            ),
            "pooled_bond_mae_angstrom": {
                name: float(np.average([
                    row[name]["bond_mae_to_mp2_angstrom"] for row in members
                ], weights=weights))
                for name in ("geometry_current", "gfn2_matched_baseline")
            },
        }
    if radial:
        row = next(item for item in report["cases"]
                   if item["id"] == "LCB26:harmonic:trans-acrolein")
        target = targets[row["id"]]
        source = json.loads((ROOT / row["source"]).read_text())
        start = np.asarray(source["coordinates_angstrom"], dtype=float)
        rng = np.random.default_rng(20261003)
        perturbation = rng.standard_normal(start.shape)
        perturbation -= np.mean(perturbation, axis=0)
        perturbation *= 0.05 / np.sqrt(np.mean(perturbation**2))
        perturbed = _optimize(
            target, fitted_parameters, start + perturbation, radial=True
        )
        original = np.asarray(
            row["geometry_current"]["optimized_coordinates_angstrom"]
        )
        alternative = np.asarray(perturbed["optimized_coordinates_angstrom"])
        centered_original = original - np.mean(original, axis=0)
        centered_alternative = alternative - np.mean(alternative, axis=0)
        u, _, vt = np.linalg.svd(centered_original.T @ centered_alternative)
        proper_rotation = u @ np.diag([
            1.0, 1.0, np.linalg.det(u @ vt)
        ]) @ vt
        aligned_rms = float(np.sqrt(np.mean((
            centered_original @ proper_rotation - centered_alternative
        ) ** 2)))
        bond_indices = np.asarray([
            bond["atoms_zero_based"] for bond in target["bonds"]
        ], dtype=int)
        original_lengths = np.linalg.norm(
            original[bond_indices[:, 0]] - original[bond_indices[:, 1]], axis=1
        )
        alternative_lengths = np.linalg.norm(
            alternative[bond_indices[:, 0]] - alternative[bond_indices[:, 1]], axis=1
        )
        report["perturbed_start_check"] = {
            "id": row["id"], "seed": 20261003,
            "initial_perturbation_coordinate_rms_angstrom": 0.05,
            "converged": perturbed["converged"],
            "active_coordinate_bounds": perturbed["active_coordinate_bounds"],
            "final_coordinate_rms_difference_angstrom": float(np.sqrt(
                np.mean((original - alternative)**2)
            )),
            "final_aligned_coordinate_rms_difference_angstrom": aligned_rms,
            "final_bond_length_max_difference_angstrom": float(np.max(
                np.abs(original_lengths - alternative_lengths)
            )),
        }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("matched summaries", report["validation_summary"],
          report["external_validation_summary"], flush=True)


def main(*, radial=False):
    report_path = RADIAL_REPORT if radial else REPORT
    data = json.loads(DATA.read_text())
    training = [raw for raw in data["cases"] if raw["split"] == "train"]
    if len(training) != 11:
        raise RuntimeError("LCB26 training split changed")
    fit, prepared, attempts = _fit(training, radial=radial)
    report = {
        "schema": ("matrix.localized_gfn2_geometry_current_radial_fit_validation.v1"
                   if radial else "matrix.localized_gfn2_geometry_current_fit_validation.v1"),
        "model": ("GFN2 + sum_b -0.5 exp[(alpha_A+alpha_B)/2 + "
                  "(beta_A+beta_B)(R-2 bohr)/2] K_b(R)^2/Delta_b(R)"
                  if radial else
                  "GFN2 + sum_b -0.5 sqrt(lambda_A lambda_B) K_b(R)^2/Delta_b(R)"),
        "parameters": dict(zip(
            (tuple("log_amplitude_" + element for element in ELEMENTS)
             + tuple("radial_slope_" + element for element in ELEMENTS))
            if radial else ELEMENTS,
            fit.x.tolist(), strict=True,
        )),
        "adjustable_parameters": 8 if radial else 4,
        "fixed_radial_center_bohr": RADIAL_CENTER_BOHR if radial else None,
        "fit_objective": "MP2 equilibrium force matching on 11 LCB26 harmonic training molecules plus H2 MP2/def2-TZVP; no fitted frequency or geometry target",
        "fit_success": bool(fit.success), "fit_message": str(fit.message),
        "fit_evaluations": int(fit.nfev), "fit_cost": float(fit.cost),
        "fit_initializations": [
            {"initial": initial.tolist(), "cost": float(attempt.cost),
             "success": bool(attempt.success)}
            for initial, attempt in zip(
                ((np.r_[np.full(4, -1.5), np.zeros(4)],
                  np.r_[[0.0, -1.0, -1.0, -1.0], [-2.5, 0.0, 0.0, 0.0]])
                 if radial else (np.full(4, 0.3),)),
                attempts, strict=True,
            )
        ],
        "training_gradient_rms_hartree_per_bohr": {
            name: float(np.sqrt(np.mean(_combine(
                base_energy, base_gradient, channels, fit.x, radial=radial
            )[1] ** 2)))
            for name, base_energy, base_gradient, channels in prepared
        },
        "diagnostic_scf_tolerances": DIAGNOSTIC_SCF,
        "fit_data": str(DATA.relative_to(ROOT)),
        "fit_data_sha256": _sha256(DATA),
        "validation_warning": "These held-out LCB26 cases were consulted during earlier model development; this is predictive from source geometry but not blind model selection.",
        "cases": [],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    index = json.loads(INDEX.read_text())
    indexed = {row["identifier"]: row for row in index["records"]}
    for target in data["cases"]:
        if target["split"] not in {"validation", "external_validation"}:
            continue
        harmonic = json.loads((ROOT / target["source"]).read_text())
        source_path = ROOT / "data/lcb26" / indexed[
            harmonic["parent_identifier"]
        ]["record_path"]
        source = json.loads(source_path.read_text())
        if source["atoms"] != target["symbols"]:
            raise RuntimeError(f"source atom order changed: {target['id']}")
        start = np.asarray(source["coordinates_angstrom"], dtype=float)
        raw = _case(target["id"], target["split"], target["symbols"],
                    start, target["charge"], target["multiplicity"], source_path)
        target_bonds = [row["atoms_zero_based"] for row in target["bonds"]]
        source_bonds = [row["atoms_zero_based"] for row in raw["bonds"]]
        if source_bonds != target_bonds:
            raise RuntimeError(f"source bond topology changed: {target['id']}")
        result = _optimize(raw, fit.x, start, radial=radial)
        optimized_xyz = np.asarray(result["optimized_coordinates_angstrom"])
        result["bond_mae_to_mp2_angstrom"] = _bond_mae(
            np.asarray(target["coordinates_angstrom"]), optimized_xyz,
            target["bonds"],
        )
        row = {
            "id": target["id"], "split": target["split"],
            "source": str(source_path.relative_to(ROOT)),
            "source_sha256": _sha256(source_path),
            "initial_bond_mae_to_mp2_angstrom": _bond_mae(
                np.asarray(target["coordinates_angstrom"]), start,
                target["bonds"],
            ),
            "geometry_current": result,
        }
        report["cases"].append(row)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print("validated", target["id"], result["converged"],
              result["bond_mae_to_mp2_angstrom"], flush=True)
    for split in ("validation", "external_validation"):
        members = [row for row in report["cases"] if row["split"] == split]
        report[split + "_summary"] = {
            "count": len(members),
            "all_converged": all(row["geometry_current"]["converged"] for row in members),
            "pooled_initial_bond_mae_angstrom": float(np.mean([
                row["initial_bond_mae_to_mp2_angstrom"] for row in members
            ])),
            "pooled_optimized_bond_mae_angstrom": float(np.mean([
                row["geometry_current"]["bond_mae_to_mp2_angstrom"] for row in members
            ])),
        }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("summary", report["validation_summary"],
          report["external_validation_summary"], flush=True)


if __name__ == "__main__":
    radial_requested = "--radial-fit" in sys.argv[1:]
    if "--frequency-pilot" in sys.argv[1:]:
        frequency_pilot()
    elif "--baseline-only" in sys.argv[1:]:
        baseline_only(radial=radial_requested)
    else:
        main(radial=radial_requested)
