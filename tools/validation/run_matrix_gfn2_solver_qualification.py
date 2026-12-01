#!/usr/bin/env python3
"""Qualify hybrid SP2, Newton--Schulz, batching, and implicit derivatives."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path

import numpy as np

from matrix_gfn2 import (
    GFN2Calculator,
    implicit_fixed_point_vjp,
    mixed_precision_square,
    newton_schulz_inverse_sqrt,
)


def run() -> dict[str, object]:
    product_backend = os.environ.get(
        "MATRIX_SP2_PRODUCT_BACKEND", "numpy"
    ).strip().lower()
    acceptance = {
        "inverse_sqrt_residual": 5.0e-12,
        "mixed_product_max_absolute": 5.0e-5,
        "sp2_energy_max_absolute_hartree": 2.0e-10,
        "sp2_gradient_max_absolute_hartree_per_bohr": 2.0e-7,
        "sp2_charge_max_absolute_electron": 2.0e-8,
        "batch_energy_max_absolute_hartree": 1.0e-12,
        "implicit_adjoint_residual": 1.0e-12,
    }
    rng = np.random.default_rng(20260923)
    factor = rng.normal(size=(24, 24))
    overlap = factor @ factor.T + np.eye(24)
    inverse = newton_schulz_inverse_sqrt(overlap)

    matrix = rng.normal(size=(48, 48))
    matrix = 0.5 * (matrix + matrix.T)
    matrix[np.diag_indices_from(matrix)] *= 20.0
    mixed_error = float(
        np.max(
            np.abs(
                mixed_precision_square(matrix, backend=product_backend)
                - matrix @ matrix
            )
        )
    )

    molecular_cases = (
        (
            "hydrogen",
            ("H", "H"),
            np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37))),
        ),
        (
            "water",
            ("O", "H", "H"),
            np.asarray(((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284), (-0.758602, 0.0, 0.504284))),
        ),
    )
    cases = []
    for name, atoms, coordinates in molecular_cases:
        diagonal = GFN2Calculator(
            atoms, density_solver="diagonalization"
        ).evaluate(coordinates)
        purified = GFN2Calculator(
            atoms,
            density_solver="sp2",
            dense_sp2_min_orbitals=1,
        ).evaluate(coordinates)
        cases.append(
            {
                "case_id": name,
                "solver": purified.density_solver,
                "energy_absolute_hartree": abs(
                    purified.energy_hartree - diagonal.energy_hartree
                ),
                "gradient_max_absolute_hartree_per_bohr": float(
                    np.max(
                        np.abs(
                            purified.gradient_hartree_per_bohr
                            - diagonal.gradient_hartree_per_bohr
                        )
                    )
                ),
                "charge_max_absolute_electron": float(
                    np.max(
                        np.abs(
                            purified.charges_electron - diagonal.charges_electron
                        )
                    )
                ),
            }
        )
    open_shell = GFN2Calculator(
        ("H",),
        multiplicity=2,
        density_solver="sp2",
        dense_sp2_min_orbitals=1,
    ).evaluate(np.zeros((1, 3)))

    batch_calculator = GFN2Calculator(("H", "H"))
    coordinates = molecular_cases[0][2]
    batch = batch_calculator.evaluate_batch(
        np.stack((coordinates, coordinates)), workers=2
    )
    batch_error = abs(batch[0].energy_hartree - batch[1].energy_hartree)

    state = np.asarray(((0.2, 0.1), (-0.1, 0.3)))
    parameters = np.asarray(((1.0, 0.2), (0.4, -0.3)))
    cotangent = np.asarray((0.7, -0.2))
    implicit = implicit_fixed_point_vjp(state, parameters, cotangent)

    maxima = {
        "inverse_sqrt_residual": inverse.residual,
        "mixed_product_max_absolute": mixed_error,
        "sp2_energy_max_absolute_hartree": max(
            case["energy_absolute_hartree"] for case in cases
        ),
        "sp2_gradient_max_absolute_hartree_per_bohr": max(
            case["gradient_max_absolute_hartree_per_bohr"] for case in cases
        ),
        "sp2_charge_max_absolute_electron": max(
            case["charge_max_absolute_electron"] for case in cases
        ),
        "batch_energy_max_absolute_hartree": batch_error,
        "implicit_adjoint_residual": implicit.residual,
    }
    passed = (
        inverse.converged
        and open_shell.density_solver == "diagonalization"
        and all(case["solver"] == "dense-sp2" for case in cases)
        and all(maxima[name] <= limit for name, limit in acceptance.items())
    )
    return {
        "schema": "matrix.gfn2.hybrid-solver-qualification.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "passed": passed,
        "sp2_product_backend": product_backend,
        "acceptance": acceptance,
        "maxima": maxima,
        "newton_schulz_iterations": inverse.iterations,
        "open_shell_fallback_solver": open_shell.density_solver,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
