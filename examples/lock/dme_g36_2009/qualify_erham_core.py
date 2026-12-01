#!/usr/bin/env python3
"""Numerically qualify the molecule-independent ERHAM core through J=80."""
from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages" / "matrix-rovib" / "src"))

from matrix_rovib.erham import (  # noqa: E402
    ERHAMFourierTerm,
    _diagonalize_erham_symmetry,
    _erham_exchange_phase,
    erham_jsym,
    erham_hamiltonian_motion_derivative,
    erham_operator_matrices,
    erham_species_class,
)
from matrix_rovib.erham_fit import (  # noqa: E402
    ERHAMMotionVariable,
    ERHAMObservation,
    erham_model_coefficients,
    erham_motion_jacobian,
    evaluate_erham_observations,
    shift_erham_motions,
)

HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("lock_dme_fit", HERE / "fit_native_erham.py")
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)


def hamiltonian(model, J: int, species: str) -> np.ndarray:
    matrices = erham_operator_matrices(model, J, species)
    coefficients = erham_model_coefficients(model)
    return sum(
        (coefficients[name] * matrix for name, matrix in matrices.items()),
        np.zeros((2 * J + 1, 2 * J + 1), dtype=complex),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "docs/reports/lock_erham_core_qualification_20261018.json")
    parser.add_argument(
        "--reference", type=Path,
        default=ROOT / "docs/reports/lock_erham_core_reference_pre_vectorized_20261018.json",
    )
    args = parser.parse_args()
    model = _MODULE.dme_model()

    observations = (
        ERHAMObservation("AA", (2, 0, 2), (1, 0, 1), 1.0, 0.1),
        ERHAMObservation("EE", (3, 1, 3), (2, 1, 2), 1.0, 0.1),
        ERHAMObservation("EA", (4, 2, 3), (3, 2, 2), 1.0, 0.1),
    )
    variables = (
        ERHAMMotionVariable("rho", (1.0, 1.0), (0.0, 0.0), 1.0e-4),
        ERHAMMotionVariable("beta_rad", (0.0, 0.0), (1.0, -1.0), 1.0e-4),
        ERHAMMotionVariable("alpha_rad", (0.0, 0.0), (0.0, 0.0), 1.0e-4, (1.0, -1.0)),
    )
    analytic = erham_motion_jacobian(model, observations, variables)
    finite_columns = []
    for variable in variables:
        plus, _ = evaluate_erham_observations(
            shift_erham_motions(model, variable, variable.finite_step), observations
        )
        minus, _ = evaluate_erham_observations(
            shift_erham_motions(model, variable, -variable.finite_step), observations
        )
        finite_columns.append((plus - minus) / (2.0 * variable.finite_step))
    finite = np.column_stack(finite_columns)
    derivative_error = np.abs(analytic - finite)
    general_model = replace(
        model,
        fourier_terms=model.fourier_terms + (
            ERHAMFourierTerm(
                "principal-derivative", 0.013, ((1, 0),),
                operator="DeltaJK", operator_frame="principal",
            ),
            ERHAMFourierTerm(
                "rho-frame-derivative", 0.017, ((0, 1),),
                operator="deltaK", operator_frame="rho",
            ),
            ERHAMFourierTerm(
                "effective-phase-derivative", 0.019, ((1, 0),),
                operator="DeltaJ", operator_frame="effective-phase",
            ),
        ),
    )
    general_derivative_errors = []
    step = 1.0e-4
    for motion_index in range(2):
        for field in ("rho", "beta_rad", "alpha_rad"):
            displaced = []
            for sign in (1.0, -1.0):
                motions = list(general_model.motions)
                motion = motions[motion_index]
                motions[motion_index] = replace(
                    motion, **{field: getattr(motion, field) + sign * step}
                )
                displaced.append(replace(general_model, motions=tuple(motions)))
            finite_matrix = (
                hamiltonian(displaced[0], 3, "EE")
                - hamiltonian(displaced[1], 3, "EE")
            ) / (2.0 * step)
            analytic_matrix = erham_hamiltonian_motion_derivative(
                general_model, 3, "EE", motion_index, field
            )
            general_derivative_errors.append(
                float(np.max(np.abs(finite_matrix - analytic_matrix)))
            )

    msym = (
        (3, 2, 4, 4, 2, 3, 0, 3, 1, 0),
        (3, 2, 1, 3, 0, 0, 0, 3, 0, 0),
        (0, 0, 2, 1, 0, 0, 0, 0, 1, 0),
    )
    symmetry_checks = []
    for code in range(-5, 5):
        for nc in (-1, 1):
            candidate = replace(model, symmetry_code=code, projection_sign=nc)
            for kappa in (0, 1):
                for trig_parity in (-1, 1):
                    for imaginary in (False, True):
                        expected_phase = trig_parity * (1 if kappa % 2 == 0 else -1)
                        if abs(code) == 4:
                            expected_phase = trig_parity
                        if code == 2 and imaginary and nc == -1:
                            expected_phase = -expected_phase
                        if code == 3 and imaginary and nc == 1:
                            expected_phase = -expected_phase
                        symmetry_checks.append(
                            _erham_exchange_phase(
                                candidate, kappa, trig_parity, imaginary
                            ) == expected_phase
                        )
            for species in candidate.species:
                isz = erham_species_class(candidate, species)
                expected = 0 if isz == 4 else msym[isz - 1][code + 5]
                if nc == -1 and expected not in {0, 4} and 2 <= abs(code) <= 3 and code != -3:
                    expected = 4 - expected
                actual = erham_jsym(candidate, species)
                symmetry_checks.append(actual == expected)
                # Every supported phase convention must still generate a Hermitian operator.
                matrix = erham_operator_matrices(candidate, 3, species)["phiJ10"]
                symmetry_checks.append(bool(np.allclose(matrix, matrix.conj().T, atol=1.0e-12)))

    timings = []
    spectral_errors = []
    for J in (20, 40, 60, 80):
        start = perf_counter()
        matrix = hamiltonian(model, J, "AA")
        assembled = perf_counter() - start
        start = perf_counter()
        reduced_values, _vectors, components = _diagonalize_erham_symmetry(
            matrix, J, erham_jsym(model, "AA")
        )
        reduced = perf_counter() - start
        start = perf_counter()
        dense_values = np.linalg.eigvalsh(matrix)
        dense = perf_counter() - start
        error = float(np.max(np.abs(np.sort(reduced_values) - dense_values)))
        spectral_errors.append(error)
        timings.append({
            "J": J,
            "dimension": 2 * J + 1,
            "symmetry_blocks": [len(component) for component in components],
            "assembly_s": assembled,
            "reduced_diagonalization_s": reduced,
            "dense_diagonalization_s": dense,
            "diagonalization_speedup": dense / reduced if reduced else None,
            "maximum_dense_difference_MHz": error,
        })

    derivative_tolerance = 2.0e-5
    spectral_tolerance_MHz = 2.0e-6
    if args.reference.exists():
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        old_by_j = {row["J"]: row for row in reference["benchmark"]}
        for row in timings:
            before = old_by_j[row["J"]]["assembly_s"]
            row["reference_assembly_s"] = before
            row["assembly_speedup_vs_pre_vectorized"] = before / row["assembly_s"]
    payload = {
        "schema": "matrix.lock.erham-core-qualification.v1",
        "scope": "general ERHAM symmetry, analytic motion derivatives, exact subblocks and J<=80 performance",
        "derivatives": {
            "variables": [variable.name for variable in variables],
            "maximum_absolute_difference_MHz": float(np.max(derivative_error)),
            "rms_difference_MHz": float(np.sqrt(np.mean(derivative_error**2))),
            "finite_difference_step": 1.0e-4,
            "tolerance_MHz": derivative_tolerance,
            "general_fourier_operator_maximum_difference_MHz": max(
                general_derivative_errors
            ),
        },
        "symmetry": {
            "codes": list(range(-5, 5)),
            "projection_signs": [-1, 1],
            "checks": len(symmetry_checks),
            "passed": sum(symmetry_checks),
        },
        "benchmark": timings,
        "performance_change": (
            "Vectorized two-axis energy projection and B_kprq assembly; "
            "cached immutable rotational registries."
        ),
        "status": "qualified" if (
            np.max(derivative_error) <= derivative_tolerance
            and max(general_derivative_errors) <= derivative_tolerance
            and all(symmetry_checks)
            and max(spectral_errors) <= spectral_tolerance_MHz
        ) else "not qualified",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["status"] == "qualified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
