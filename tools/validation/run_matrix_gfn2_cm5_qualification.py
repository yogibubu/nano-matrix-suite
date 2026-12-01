#!/usr/bin/env python3
"""Qualify whole-molecule GFN2-Hirshfeld/CM5 populations."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

import numpy as np

from matrix_gfn2 import GFN2Calculator, hirshfeld_cm5_charges


CASE_NAMES = ("water_equilibrium", "ammonium", "hydroxyl_radical", "iron_oxide")
ANGSTROM_TO_BOHR = 1.0 / 0.529177210903


def run(corpus: dict[str, object]) -> dict[str, object]:
    selected = {case["case_id"]: case for case in corpus["cases"]}
    records = []
    for name in CASE_NAMES:
        case = selected[name]
        coordinates = np.asarray(case["coordinates_angstrom"], dtype=float)
        calculator = GFN2Calculator(
            case["atoms"],
            charge=case["charge"],
            multiplicity=case["multiplicity"],
        )
        result = calculator.evaluate(coordinates, compute_cm5=True)
        basis = calculator._model(coordinates * ANGSTROM_TO_BOHR)[0]
        _, coarse_cm5 = hirshfeld_cm5_charges(
            calculator.atomic_numbers,
            coordinates * ANGSTROM_TO_BOHR,
            result.density,
            basis,
            calculator.parameters,
            molecular_charge=calculator.charge,
            multiplicity=calculator.multiplicity,
            grid_level=2,
        )
        assert result.cm5_charges_electron is not None
        records.append(
            {
                "case_id": name,
                "cm5_charges_electron": result.cm5_charges_electron.tolist(),
                "charge_residual_electron": abs(
                    float(np.sum(result.cm5_charges_electron)) - case["charge"]
                ),
                "grid_level_2_to_3_max_absolute_electron": float(
                    np.max(np.abs(result.cm5_charges_electron - coarse_cm5))
                ),
            }
        )
    acceptance = {
        "charge_residual_electron": 1.0e-10,
        "grid_level_2_to_3_max_absolute_electron": 5.0e-5,
    }
    passed = all(
        all(record[name] <= limit for name, limit in acceptance.items())
        for record in records
    )
    return {
        "schema": "matrix.gfn2.cm5-qualification.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "definition": "GFN2 neutral-proatom Hirshfeld plus canonical CM5PAC-2015 mapping",
        "acceptance": acceptance,
        "passed": passed,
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
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
