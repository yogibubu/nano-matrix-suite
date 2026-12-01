#!/usr/bin/env python3
"""Qualify autonomous MATRIX optimization and vibrations against frozen xTB."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

import numpy as np

from matrix_gfn2 import (
    GFN2Calculator,
    harmonic_analysis,
    numerical_hessian,
    optimize_geometry,
)


def _aligned_rmsd(left: np.ndarray, right: np.ndarray) -> float:
    first = np.asarray(left, dtype=float) - np.mean(left, axis=0)
    second = np.asarray(right, dtype=float) - np.mean(right, axis=0)
    u, _, vh = np.linalg.svd(first.T @ second)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vh))
    rotation = u @ correction @ vh
    difference = first @ rotation - second
    return float(np.sqrt(np.mean(np.sum(difference**2, axis=1))))


def run(reference: dict[str, object]) -> dict[str, object]:
    acceptance = reference["acceptance"]
    records = []
    for case in reference["cases"]:
        calculator = GFN2Calculator(
            case["atoms"],
            charge=case["charge"],
            multiplicity=case["multiplicity"],
        )
        optimization = optimize_geometry(
            calculator, np.asarray(case["initial_coordinates_angstrom"], dtype=float)
        )
        monotonic = all(
            right.energy_hartree <= left.energy_hartree + 1.0e-12
            for left, right in zip(
                optimization.trajectory, optimization.trajectory[1:], strict=False
            )
        )
        optimized_errors = {
            "optimized_energy_absolute_hartree": abs(
                optimization.energy_hartree - case["optimized_energy_hartree"]
            ),
            "optimized_aligned_rmsd_angstrom": _aligned_rmsd(
                optimization.coordinates_angstrom,
                np.asarray(case["optimized_coordinates_angstrom"], dtype=float),
            ),
            "optimized_gradient_max_hartree_per_bohr": float(
                np.max(np.linalg.norm(optimization.gradient_hartree_per_bohr, axis=1))
            ),
        }
        hessian = numerical_hessian(
            calculator, np.asarray(case["optimized_coordinates_angstrom"], dtype=float)
        )
        harmonic = harmonic_analysis(
            hessian,
            np.asarray(case["optimized_coordinates_angstrom"], dtype=float),
            np.asarray(case["masses_amu"], dtype=float),
        )
        reference_hessian = np.asarray(case["hessian_hartree_per_bohr2"], dtype=float)
        reference_frequencies = np.asarray(case["frequencies_cm1"], dtype=float)
        nonrigid_reference = reference_frequencies[harmonic.rigid_mode_count :]
        vibrational_errors = {
            "hessian_max_absolute_hartree_per_bohr2": float(
                np.max(np.abs(hessian - reference_hessian))
            ),
            "frequency_max_absolute_cm1": float(
                np.max(np.abs(harmonic.frequencies_cm1 - nonrigid_reference))
            ),
        }
        optimization_passed = optimization.converged and monotonic and all(
            optimized_errors[name] <= acceptance[name] for name in optimized_errors
        )
        vibration_passed = all(
            vibrational_errors[name] <= acceptance[name]
            for name in vibrational_errors
        )
        records.append(
            {
                "case_id": case["case_id"],
                "optimization": {
                    "converged": optimization.converged,
                    "iterations": optimization.iterations,
                    "monotonic_energy": monotonic,
                    "errors": optimized_errors,
                    "passed": optimization_passed,
                },
                "vibrations": {
                    "rigid_mode_count": harmonic.rigid_mode_count,
                    "frequencies_cm1": harmonic.frequencies_cm1.tolist(),
                    "errors": vibrational_errors,
                    "passed": vibration_passed,
                },
            }
        )
    maxima = {
        name: max(
            record[section]["errors"][name]
            for record in records
        )
        for section in ("optimization", "vibrations")
        for name in next(iter(records))[section]["errors"]
    }
    optimizer_passed = all(record["optimization"]["passed"] for record in records)
    vibrations_passed = all(record["vibrations"]["passed"] for record in records)
    return {
        "schema": "matrix.gfn2.workflow-qualification-report.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "reference_schema": reference["schema"],
        "acceptance": acceptance,
        "maxima": maxima,
        "optimizer_trajectory_parity": optimizer_passed,
        "vibrational_parity": vibrations_passed,
        "cases": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(json.loads(args.reference.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["optimizer_trajectory_parity"] and report["vibrational_parity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
