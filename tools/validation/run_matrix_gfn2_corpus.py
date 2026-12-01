#!/usr/bin/env python3
"""Run the autonomous MATRIX-GFN2 calculator against the frozen 18-case corpus."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

import numpy as np

from matrix_gfn2 import GFN2Calculator


def _maximum_error(
    candidate: np.ndarray, reference: object, mask: object | None = None
) -> float:
    difference = np.abs(candidate - np.asarray(reference, dtype=float))
    if mask is not None:
        difference = difference[np.asarray(mask, dtype=bool)]
    return 0.0 if difference.size == 0 else float(np.max(difference))


def run(corpus: dict[str, object]) -> dict[str, object]:
    acceptance = corpus["acceptance"]
    oracle = corpus.get("oracle", {})
    calculator_settings = {
        "temperature_kelvin": float(
            oracle.get("electronic_temperature_kelvin", 300.0)
        ),
        "scf_energy_tolerance_hartree": float(
            oracle.get("reported_scf_energy_convergence_hartree", 1.0e-8)
        ),
        "scf_wavefunction_tolerance_electron": float(
            oracle.get("reported_wavefunction_convergence_electron", 1.0e-6)
        ),
        "maximum_scf_iterations": int(oracle.get("maximum_scf_iterations", 250)),
    }
    records = []
    for reference in corpus["cases"]:
        calculator = GFN2Calculator(
            reference["atoms"],
            charge=reference["charge"],
            multiplicity=reference["multiplicity"],
            **calculator_settings,
        )
        result = calculator.evaluate(np.asarray(reference["coordinates_angstrom"], dtype=float))
        errors = {
            "energy_absolute_hartree": abs(
                result.energy_hartree - float(reference["energy_hartree"])
            ),
            "gradient_max_absolute_hartree_per_bohr": _maximum_error(
                result.gradient_hartree_per_bohr,
                reference["gradient_hartree_per_bohr"],
            ),
            "charge_max_absolute_electron": _maximum_error(
                result.charges_electron, reference["charges_electron"]
            ),
            "bond_order_max_absolute": _maximum_error(
                result.bond_orders,
                reference["bond_orders"],
                reference.get("bond_order_reported_mask"),
            ),
        }
        records.append(
            {
                "case_id": reference["case_id"],
                "converged": result.converged,
                "iterations": result.iterations,
                "errors": errors,
                "passed": result.converged
                and all(errors[name] <= float(limit) for name, limit in acceptance.items()),
            }
        )
    maxima = {
        name: max(record["errors"][name] for record in records)
        for name in acceptance
    }
    return {
        "schema": "matrix.gfn2.autonomous-parity-report.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "corpus_schema": corpus["schema"],
        "calculator": "MATRIX-GFN2 autonomous dense ISCF",
        "calculator_scf_settings": calculator_settings,
        "gradient": "analytic stationary-Lagrangian gradient of the complete converged energy",
        "reference_policy": corpus.get("reference_policy"),
        "acceptance": acceptance,
        "maxima": maxima,
        "passed_cases": sum(record["passed"] for record in records),
        "total_cases": len(records),
        "production_parity": all(record["passed"] for record in records),
        "cases": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(json.loads(args.corpus.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["production_parity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
