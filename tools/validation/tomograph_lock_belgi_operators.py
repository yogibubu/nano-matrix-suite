#!/usr/bin/env python3
"""Blind operator tomography for the residual LOCK/BELGI differential."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages/matrix-rovib/src"))
sys.path.insert(0, str(ROOT / "examples/lock/belgi_2mf_global"))

from matrix_rovib import RAMOneTopParameters, solve_ram_one_top_k_contracted  # noqa: E402
from refine_k import _state_id  # noqa: E402


CANDIDATES = ("HJ", "HJK", "HKJ", "h1", "h2", "h3")
CM1_TO_MHZ = 29_979.2458


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values * values)))


def _metrics(values: np.ndarray) -> dict[str, float | int]:
    return {
        "count": int(len(values)),
        "rms_MHz": _rms(values),
        "mean_MHz": float(np.mean(values)),
        "maximum_absolute_MHz": float(np.max(np.abs(values))),
        "p95_absolute_MHz": float(np.quantile(np.abs(values), 0.95)),
    }


def _load(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _rows(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _predictions(solution, rows, indices) -> np.ndarray:
    return np.fromiter(
        (
            solution.blocks[int(row["J_upper"])].energies_MHz[
                indices[_state_id(row, "upper")]
            ]
            - solution.blocks[int(row["J_lower"])].energies_MHz[
                indices[_state_id(row, "lower")]
            ]
            for row in rows
        ),
        dtype=float,
        count=len(rows),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-report", type=Path, required=True)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-nonlinear", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    fit = _load(args.fit_report)
    rows = _rows(args.lines)
    if len(rows) != len(fit["comparisons"]):
        raise ValueError("fit report and line list lengths differ")
    parameters = RAMOneTopParameters.from_cm1(**fit["fitted_ram_parameters_cm-1"])
    indices = {item["state_id"]: int(item["reference_index"]) for item in fit["state_assignments"]}
    configuration = fit["configuration"]
    started = time.perf_counter()
    solution = solve_ram_one_top_k_contracted(
        parameters,
        j_values=range(71),
        k_truncation=int(configuration["k_truncation"]),
        torsional_states_per_symmetry=int(configuration["torsional_states_per_symmetry"]),
        levels_per_symmetry=int(configuration["retained_levels_per_symmetry"]),
        workers=args.workers,
        compute_parameter_derivatives=True,
        parameter_derivative_names=CANDIDATES,
        contracted_basis_response=False,
    )
    baseline = _predictions(solution, rows, indices)
    belgi = np.asarray([float(item["belgi_MHz"]) for item in fit["comparisons"]])
    stored = np.asarray([float(item["calculated_MHz"]) for item in fit["comparisons"]])
    parity = baseline - stored
    residual = baseline - belgi
    design = np.empty((len(rows), len(CANDIDATES)))
    for column, name in enumerate(CANDIDATES):
        design[:, column] = np.fromiter(
            (
                solution.blocks[int(row["J_upper"])].parameter_derivatives_MHz[name][
                    indices[_state_id(row, "upper")]
                ]
                - solution.blocks[int(row["J_lower"])].parameter_derivatives_MHz[name][
                    indices[_state_id(row, "lower")]
                ]
                for row in rows
            ),
            dtype=float,
            count=len(rows),
        )
    source_lines = np.asarray([int(row["source_line"]) for row in rows])
    train = source_lines % 5 != 2
    holdout = ~train
    scales = np.maximum(np.linalg.norm(design[train], axis=0), 1.0)
    normalized = design / scales
    coefficients_scaled, *_ = np.linalg.lstsq(normalized[train], -residual[train], rcond=1.0e-11)
    coefficients = coefficients_scaled / scales
    linear_residual = residual + design @ coefficients
    singular = np.linalg.svd(normalized[train], compute_uv=False)

    nonlinear = None
    if args.verify_nonlinear:
        displaced = replace(
            parameters,
            **{
                name: float(getattr(parameters, name) + coefficients[index])
                for index, name in enumerate(CANDIDATES)
            },
        )
        nonlinear_solution = solve_ram_one_top_k_contracted(
            displaced,
            j_values=range(71),
            k_truncation=int(configuration["k_truncation"]),
            torsional_states_per_symmetry=int(configuration["torsional_states_per_symmetry"]),
            levels_per_symmetry=int(configuration["retained_levels_per_symmetry"]),
            workers=args.workers,
        )
        nonlinear_residual = _predictions(nonlinear_solution, rows, indices) - belgi
        nonlinear = {
            "all": _metrics(nonlinear_residual),
            "training": _metrics(nonlinear_residual[train]),
            "holdout": _metrics(nonlinear_residual[holdout]),
            "linearization_maximum_difference_MHz": float(
                np.max(np.abs(nonlinear_residual - linear_residual))
            ),
        }

    payload = {
        "schema": "matrix.lock.ram_k_operator_tomography.v1",
        "fit_report": str(args.fit_report),
        "configuration": {
            "line_count": len(rows),
            "J_max": 70,
            "workers": args.workers,
            "candidate_operators": list(CANDIDATES),
            "training_rule": "source_line modulo 5; residue two is blind holdout",
            "elapsed_seconds": time.perf_counter() - started,
        },
        "frozen_prediction_parity": _metrics(parity),
        "design": {
            "rank": int(np.linalg.matrix_rank(normalized[train], tol=singular[0] * 1.0e-11)),
            "singular_values": singular.tolist(),
            "condition_number": float(singular[0] / singular[-1]),
        },
        "coefficients": [
            {
                "name": name,
                "delta_MHz": float(coefficients[index]),
                "delta_cm-1": float(coefficients[index] / CM1_TO_MHZ),
            }
            for index, name in enumerate(CANDIDATES)
        ],
        "baseline": {
            "all": _metrics(residual),
            "training": _metrics(residual[train]),
            "holdout": _metrics(residual[holdout]),
        },
        "linear_response": {
            "all": _metrics(linear_residual),
            "training": _metrics(linear_residual[train]),
            "holdout": _metrics(linear_residual[holdout]),
        },
        "nonlinear_verification": nonlinear,
        "acceptance": {
            "frozen_prediction_parity": float(np.max(np.abs(parity))) < 1.0e-6,
            "full_rank": int(np.linalg.matrix_rank(normalized[train])) == len(CANDIDATES),
            "blind_holdout_improves": _rms(linear_residual[holdout]) < _rms(residual[holdout]),
            "below_0_1_kHz_RMS": _rms(linear_residual) < 1.0e-4,
        },
    }
    payload["passed"] = all(
        value for key, value in payload["acceptance"].items() if key != "below_0_1_kHz_RMS"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"RAM operator tomography: {_rms(residual) * 1e3:.3f} -> "
        f"{_rms(linear_residual) * 1e3:.3f} kHz; holdout "
        f"{_rms(residual[holdout]) * 1e3:.3f} -> {_rms(linear_residual[holdout]) * 1e3:.3f} kHz"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
