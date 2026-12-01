#!/usr/bin/env python3
"""Recompute the frozen LOCK/BELGI RAM K-contracted reference."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages/matrix-rovib/src"))
sys.path.insert(0, str(ROOT / "examples/lock/belgi_2mf_global"))

from matrix_rovib import RAMOneTopParameters, solve_ram_one_top_k_contracted  # noqa: E402
from refine_k import _rows, _state_id  # noqa: E402

REFERENCE = ROOT / "docs/reports/lock_belgi_2mf_ram_k_global_fit_observed_20261015.json.gz"
LINES = ROOT / "examples/lock/belgi_2mf_global/lines.csv.gz"


def _load_reference() -> dict:
    with gzip.open(REFERENCE, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _prediction_parity(reference: dict, j_max: int, workers: int) -> dict:
    configuration = reference["configuration"]
    parameters = RAMOneTopParameters.from_cm1(**reference["fitted_ram_parameters_cm-1"])
    solution = solve_ram_one_top_k_contracted(
        parameters,
        j_values=range(j_max + 1),
        k_truncation=configuration["k_truncation"],
        torsional_states_per_symmetry=configuration["torsional_states_per_symmetry"],
        levels_per_symmetry=configuration["retained_levels_per_symmetry"],
        workers=workers,
    )
    rows = _rows(LINES, j_max)
    assignments = {
        item["state_id"]: int(item["reference_index"])
        for item in reference["state_assignments"]
        if int(item["J"]) <= j_max
    }
    stored = {int(item["source_line"]): item for item in reference["comparisons"]}
    differences = []
    for row in rows:
        lower_id, upper_id = _state_id(row, "lower"), _state_id(row, "upper")
        calculated = (
            solution.blocks[int(row["J_upper"])].energies_MHz[assignments[upper_id]]
            - solution.blocks[int(row["J_lower"])].energies_MHz[assignments[lower_id]]
        )
        differences.append(calculated - float(stored[int(row["source_line"])]["calculated_MHz"]))
    values = np.asarray(differences)
    return {
        "j_max": j_max,
        "line_count": len(rows),
        "maximum_absolute_difference_MHz": float(np.max(np.abs(values))),
        "rms_difference_MHz": float(np.sqrt(np.mean(values * values))),
        "hermiticity_error_MHz": float(solution.hermiticity_error_MHz),
    }


def _analytic_response_check(reference: dict) -> dict:
    configuration = reference["configuration"]
    parameters = RAMOneTopParameters.from_cm1(**reference["fitted_ram_parameters_cm-1"])
    common = dict(
        j_values=(4,),
        k_truncation=configuration["k_truncation"],
        torsional_states_per_symmetry=configuration["torsional_states_per_symmetry"],
        levels_per_symmetry=27,
        workers=1,
    )
    analytic = solve_ram_one_top_k_contracted(
        parameters,
        compute_parameter_derivatives=True,
        parameter_derivative_names=("V3", "V6", "rho", "k4"),
        contracted_basis_response=True,
        **common,
    ).blocks[4]
    steps = {"V3": 0.02, "V6": 0.02, "rho": 1.0e-7, "k4": 0.02}
    result = {}
    for name, step in steps.items():
        plus = solve_ram_one_top_k_contracted(
            replace(parameters, **{name: getattr(parameters, name) + step}), **common
        ).blocks[4].energies_MHz
        minus = solve_ram_one_top_k_contracted(
            replace(parameters, **{name: getattr(parameters, name) - step}), **common
        ).blocks[4].energies_MHz
        finite = (plus - minus) / (2.0 * step)
        derivative = analytic.parameter_derivatives_MHz[name]
        count = min(30, len(finite), len(derivative))
        delta = derivative[:count] - finite[:count]
        finite_rms = float(np.sqrt(np.mean(finite[:count] ** 2)))
        error_rms = float(np.sqrt(np.mean(delta * delta)))
        result[name] = {
            "states": count,
            "rms_error": error_rms,
            "relative_rms_error": error_rms / max(finite_rms, 1.0e-14),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="recompute all J<=70 lines")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    reference = _load_reference()
    parity = _prediction_parity(reference, 70 if args.full else 8, args.workers)
    response = _analytic_response_check(reference)
    acceptance = {
        "frozen_line_parity": parity["maximum_absolute_difference_MHz"] < 1.0e-6,
        "hermitian": parity["hermiticity_error_MHz"] < 1.0e-8,
        "analytic_basis_response": all(
            item["relative_rms_error"] < 2.0e-4 for item in response.values()
        ),
        "frozen_full_reference_has_17894_lines": len(reference["comparisons"]) == 17_894,
        "frozen_full_reference_reaches_J70": reference["configuration"]["j_max"] == 70,
        "frozen_full_reference_has_full_rank": reference["metrics"]["rank"] == 21,
    }
    acceptance["passed"] = all(acceptance.values())
    payload = {
        "schema": "matrix.lock.ram_k_reference_validation.v1",
        "mode": "full" if args.full else "quick",
        "reference": str(REFERENCE.relative_to(ROOT)),
        "prediction_parity": parity,
        "analytic_contracted_basis_response": response,
        "frozen_fit_metrics": reference["metrics"],
        "acceptance": acceptance,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"RAM K {payload['mode']}: {parity['line_count']} lines, "
        f"max parity={parity['maximum_absolute_difference_MHz']:.3e} MHz, "
        f"passed={acceptance['passed']}"
    )
    return int(args.check and not acceptance["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
