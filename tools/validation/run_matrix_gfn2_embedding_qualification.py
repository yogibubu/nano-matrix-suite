#!/usr/bin/env python3
"""Qualify MATRIX point-charge embedding against a frozen xTB reference."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

import numpy as np

from matrix_gfn2 import GFN2Calculator


def run(reference: dict[str, object]) -> dict[str, object]:
    case = reference["case"]
    calculator = GFN2Calculator(
        case["atoms"],
        point_charges_electron=case["point_charges_electron"],
        point_charge_coordinates_angstrom=np.asarray(
            case["point_charge_coordinates_angstrom"], dtype=float
        ),
    )
    result = calculator.evaluate(np.asarray(case["coordinates_angstrom"], dtype=float))
    errors = {
        "energy_absolute_hartree": abs(result.energy_hartree - case["energy_hartree"]),
        "qm_gradient_max_absolute_hartree_per_bohr": float(
            np.max(
                np.abs(
                    result.gradient_hartree_per_bohr
                    - np.asarray(case["gradient_hartree_per_bohr"], dtype=float)
                )
            )
        ),
        "point_gradient_max_absolute_hartree_per_bohr": float(
            np.max(
                np.abs(
                    result.point_charge_gradient_hartree_per_bohr
                    - np.asarray(
                        case["point_charge_gradient_hartree_per_bohr"], dtype=float
                    )
                )
            )
        ),
        "total_translation_gradient_hartree_per_bohr": float(
            np.max(
                np.abs(
                    np.sum(result.gradient_hartree_per_bohr, axis=0)
                    + np.sum(result.point_charge_gradient_hartree_per_bohr, axis=0)
                )
            )
        ),
    }
    acceptance = reference["acceptance"]
    passed = all(errors[name] <= acceptance[name] for name in errors)
    return {
        "schema": "matrix.gfn2.point-charge-qualification-report.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "reference_schema": reference["schema"],
        "acceptance": acceptance,
        "errors": errors,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(json.loads(args.reference.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
