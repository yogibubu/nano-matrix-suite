"""Fit true-ERI radial correction to training equilibria and force constants.

The 7 validation cases and one external case are not read by the objective or
fit report. Each training geometry is optimized end-to-end for every candidate.
"""

from __future__ import annotations

import json
import hashlib
import sys

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from pyscf import gto, mp, scf

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT
from benchmark_atomic_force_constants import MASS_AMU, _spectrum
from fit_intrabond_synthon_continuous import GRADIENT_SCALE, INDEXED_WEIGHT
from fit_intrabond_true_eri import DATA, ERI_DATA, _prepare
from fit_intrabond_true_eri_tilt import ATOMIC_NAMES, radial_values
from fit_local_geminal import _corrected_gradient, _corrected_hessian
from validate_optimized_geometries_true_eri import _optimize


PREVIOUS_FIT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_atomic_tilt_fit_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_fit_20261003.json"
H2_REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_h2_fit_20261003.json"
GEOMETRY_SCALE_ANGSTROM = 0.005
FREQUENCY_SCALE_CM1 = 50.0
FREQUENCY_WEIGHT = 0.5
MAX_NFEV = 60


def _bond_errors(raw, optimized_coordinates):
    reference = np.asarray(raw["coordinates_angstrom"], dtype=float)
    optimized = np.asarray(optimized_coordinates, dtype=float)
    bonds = np.asarray([bond["atoms_zero_based"] for bond in raw["bonds"]], dtype=int)
    return (np.linalg.norm(optimized[bonds[:, 0]] - optimized[bonds[:, 1]], axis=1)
            - np.linalg.norm(reference[bonds[:, 0]] - reference[bonds[:, 1]], axis=1))


def main(*, h2_anchor: bool = False):
    data = json.loads(DATA.read_text())
    measurements = json.loads(ERI_DATA.read_text())
    previous = json.loads(PREVIOUS_FIT.read_text())
    eri_by_id = {case["id"]: case for case in measurements["cases"]}
    training_raw = [raw for raw in data["cases"] if raw["split"] == "train"]
    indexed_raw = [raw for raw in data["cases"] if raw["split"] == "train_geometry"]
    if len(training_raw) != 11 or len(indexed_raw) != 315:
        raise RuntimeError("LCB26 training split changed")
    training = [_prepare(raw, eri_by_id[raw["id"]]) for raw in training_raw]
    indexed = [_prepare(raw, eri_by_id[raw["id"]]) for raw in indexed_raw]
    frequencies = []
    masses = []
    for raw, case in zip(training_raw, training, strict=True):
        mass = np.asarray([MASS_AMU[symbol] for symbol in raw["symbols"]])
        masses.append(mass)
        frequencies.append(_spectrum(
            case["reference_hessian"], np.asarray(raw["coordinates_angstrom"]), mass
        ))
    bond_count = sum(len(raw["bonds"]) for raw in training_raw)
    mode_count = sum(len(frequency) for frequency in frequencies)
    initial = np.asarray(list(previous["parameters"].values()), dtype=float)
    objective_calls = 0
    h2_reference = None
    h2_case = None
    h2_calculator = None
    if h2_anchor:
        def mp2_energy(distance):
            molecule = gto.M(
                atom=[("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, distance))],
                basis="def2-tzvp", unit="Angstrom", verbose=0,
            )
            mean_field = scf.RHF(molecule).run(conv_tol=1e-12)
            if not mean_field.converged:
                raise RuntimeError("H2 reference Hartree-Fock did not converge")
            return float(mp.MP2(mean_field).run().e_tot)

        h2_reference = minimize_scalar(
            mp2_energy, bounds=(0.65, 0.85), method="bounded",
            options={"xatol": 1e-6},
        )
        if not h2_reference.success:
            raise RuntimeError("H2 MP2 reference optimization failed")
        h2_bond = next(
            item["bonds"][0] for item in measurements["cases"]
            if item["id"] == "synthetic:H2:0.74angstrom"
        )
        k = h2_bond["eri_ia_ia_hartree"]
        kp = h2_bond["frozen_eri_radial_derivative_hartree_per_bohr"]
        kpp = h2_bond["frozen_eri_radial_curvature_hartree_per_bohr2"]
        h2_case = {
            "left_element": np.array([0]), "right_element": np.array([0]),
            "distance": np.array([h2_bond["distance_bohr"]]),
            "reference_distance": np.array([h2_bond["distance_bohr"]]),
            "eri": np.array([k]), "gap": np.array([h2_bond["local_gap_hartree"]]),
            "eri_log_slope": np.array([kp / k]),
            "eri_log_curvature": np.array([kpp / k - (kp / k) ** 2]),
        }
        h2_calculator = GFN2Calculator(
            ["H", "H"], temperature_kelvin=0.0,
            density_solver="diagonalization",
        )

    def h2_equilibrium(parameters):
        def energy(distance):
            result = h2_calculator.evaluate(
                np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, distance]]),
                compute_bond_orders=False, collect_telemetry=False,
            )
            if not result.converged:
                raise RuntimeError("H2 GFN2 did not converge")
            current = h2_case | {"distance": np.array([distance * ANGSTROM_TO_BOHR])}
            correction, _, _ = radial_values(current, parameters)
            return float(result.energy_hartree + correction[0])

        optimized = minimize_scalar(
            energy, bounds=(0.65, 0.85), method="bounded",
            options={"xatol": 1e-6},
        )
        if not optimized.success:
            raise RuntimeError("H2 corrected optimization failed")
        return float(optimized.x)

    def residual(parameters):
        nonlocal objective_calls
        objective_calls += 1
        parts = []
        for raw, case, reference_frequency, mass in zip(
            training_raw, training, frequencies, masses, strict=True,
        ):
            optimized = _optimize(raw, eri_by_id[raw["id"]], parameters)
            if not optimized["converged"] or optimized["active_coordinate_bounds"]:
                raise RuntimeError(f"training optimization failed: {raw['id']}")
            bond_error = _bond_errors(raw, optimized["optimized_coordinates_angstrom"])
            parts.append(bond_error / (
                GEOMETRY_SCALE_ANGSTROM * np.sqrt(bond_count + int(h2_anchor))
            ))
            _, first, second = radial_values(case, parameters)
            hessian = _corrected_hessian(case, first, second)
            predicted_frequency = _spectrum(
                hessian, np.asarray(raw["coordinates_angstrom"]), mass
            )
            parts.append(np.sqrt(FREQUENCY_WEIGHT) * (
                predicted_frequency - reference_frequency
            ) / (FREQUENCY_SCALE_CM1 * np.sqrt(mode_count)))
        if h2_anchor:
            parts.append(np.asarray([
                (h2_equilibrium(parameters) - h2_reference.x) /
                (GEOMETRY_SCALE_ANGSTROM * np.sqrt(bond_count + 1))
            ]))
        for case in indexed:
            _, first, _ = radial_values(case, parameters)
            gradient = _corrected_gradient(case, first)
            parts.append(np.sqrt(INDEXED_WEIGHT) * gradient.ravel() / (
                GRADIENT_SCALE * np.sqrt(len(indexed) * gradient.size)
            ))
        parts.append(0.03 * parameters)
        if objective_calls % 50 == 0:
            print(f"objective calls {objective_calls}", flush=True)
        return np.concatenate(parts)

    lower = np.r_[np.zeros(4), np.full(4, -2.0), -3.0]
    upper = np.r_[np.full(4, 2.0), np.full(4, 2.0), 3.0]
    fit = least_squares(
        residual, initial, bounds=(lower, upper), max_nfev=MAX_NFEV,
        diff_step=1e-3, ftol=1e-7, xtol=1e-7, gtol=1e-7,
    )

    def training_summary(parameters):
        geometry_errors = []
        frequency_errors = []
        per_case = []
        for raw, case, reference_frequency, mass in zip(
            training_raw, training, frequencies, masses, strict=True,
        ):
            optimized = _optimize(raw, eri_by_id[raw["id"]], parameters)
            bond_error = _bond_errors(raw, optimized["optimized_coordinates_angstrom"])
            _, first, second = radial_values(case, parameters)
            predicted = _spectrum(
                _corrected_hessian(case, first, second),
                np.asarray(raw["coordinates_angstrom"]), mass,
            )
            mode_error = predicted - reference_frequency
            geometry_errors.extend(bond_error)
            frequency_errors.extend(mode_error)
            per_case.append({
                "id": raw["id"], "converged": optimized["converged"],
                "bond_mae_angstrom": float(np.mean(np.abs(bond_error))),
                "reference_geometry_frequency_mae_cm1": float(
                    np.mean(np.abs(mode_error))
                ),
            })
        return {
            "pooled_bond_mae_angstrom": float(np.mean(np.abs(geometry_errors))),
            "pooled_reference_geometry_frequency_mae_cm1": float(
                np.mean(np.abs(frequency_errors))
            ),
            "all_converged": all(item["converged"] for item in per_case),
            "cases": per_case,
        }

    report = {
        "schema": ("matrix.localized_gfn2_true_eri_equilibria_h2_fit.v1"
                   if h2_anchor else "matrix.localized_gfn2_true_eri_equilibria_fit.v1"),
        "fit_data": str(DATA.relative_to(ROOT)),
        "fit_data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "eri_data": str(ERI_DATA.relative_to(ROOT)),
        "eri_data_sha256": hashlib.sha256(ERI_DATA.read_bytes()).hexdigest(),
        "initial_fit": str(PREVIOUS_FIT.relative_to(ROOT)),
        "initial_fit_sha256": hashlib.sha256(PREVIOUS_FIT.read_bytes()).hexdigest(),
        "reproduce_fit_command": (
            "PYTHONPATH=packages/matrix-fragment-ndo/src python "
            "benchmarks/localized_gfn2_lcb26/fit_intrabond_true_eri_equilibria.py"
            + (" --h2-anchor" if h2_anchor else "")
        ),
        "coefficient_names": list(ATOMIC_NAMES),
        "parameters": dict(zip(ATOMIC_NAMES, fit.x.tolist(), strict=True)),
        "adjustable_parameters": len(ATOMIC_NAMES),
        "fixed_gap_log_slope_per_bohr": -1.2,
        "objective": {
            "optimized_training_bond_scale_angstrom": GEOMETRY_SCALE_ANGSTROM,
            "reference_geometry_frequency_scale_cm1": FREQUENCY_SCALE_CM1,
            "reference_geometry_frequency_weight": FREQUENCY_WEIGHT,
            "indexed_training_gradient_weight": INDEXED_WEIGHT,
            "indexed_training_gradient_scale_hartree_per_bohr": GRADIENT_SCALE,
            "regularization_coefficient": 0.03,
            "train_cases": len(training_raw), "train_bonds": bond_count,
            "h2_training_bonds": int(h2_anchor),
            "train_modes": mode_count, "indexed_cases": len(indexed_raw),
        },
        "optimizer": {"success": bool(fit.success), "message": str(fit.message),
                      "evaluations": int(fit.nfev), "objective_calls": objective_calls,
                      "cost": float(fit.cost)},
        "initial_training": training_summary(initial),
        "fitted_training": training_summary(fit.x),
        "h2_reference": ({
            "method": "MP2/def2-TZVP", "equilibrium_angstrom": float(h2_reference.x),
            "electronic_energy_hartree": float(h2_reference.fun),
            "optimized_initial_angstrom": h2_equilibrium(initial),
            "optimized_fitted_angstrom": h2_equilibrium(fit.x),
        } if h2_anchor else None),
        "selection_status": (
            "experimental: H2 transfer improves and LCB26 geometry/frequencies improve versus atomic Morse; not promoted"
            if h2_anchor else
            "experimental: best LCB26 geometry/frequencies of the two equilibrium fits, but poor H2 transfer; not promoted"
        ),
        "optimized_geometry_validation": (
            "docs/reports/localized_gfn2_lcb26_optimized_validation_true_eri_equilibria_h2_20261003.json"
            if h2_anchor else
            "docs/reports/localized_gfn2_lcb26_optimized_validation_true_eri_equilibria_20261003.json"
        ),
        "optimized_force_constant_validation": (
            "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_h2_force_constants_20261003.json"
            if h2_anchor else
            "docs/reports/localized_gfn2_lcb26_true_eri_equilibria_force_constants_20261003.json"
        ),
        "validation_warning": "Validation and external cases were excluded from the fit objective but had been consulted during earlier model development; these results are exploratory rather than blind.",
        "limitations": [
            "Training frequencies use analytic Hessians at MP2 reference geometries; held-out validation must recompute Hessians at optimized geometries.",
            "Exact ERIs anchor the reference geometry, while the radial continuation and gap response remain approximate.",
        ],
    }
    (H2_REPORT if h2_anchor else REPORT).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"optimizer": report["optimizer"],
                      "initial_training_pooled_bond_mae_angstrom": report[
                          "initial_training"]["pooled_bond_mae_angstrom"],
                      "fitted_training_pooled_bond_mae_angstrom": report[
                          "fitted_training"]["pooled_bond_mae_angstrom"],
                      "initial_training_frequency_mae_cm1": report[
                          "initial_training"]["pooled_reference_geometry_frequency_mae_cm1"],
                      "fitted_training_frequency_mae_cm1": report[
                          "fitted_training"]["pooled_reference_geometry_frequency_mae_cm1"],
                      "h2_reference": report["h2_reference"],
                      "parameters": report["parameters"]}, indent=2))


if __name__ == "__main__":
    main(h2_anchor="--h2-anchor" in sys.argv[1:])
