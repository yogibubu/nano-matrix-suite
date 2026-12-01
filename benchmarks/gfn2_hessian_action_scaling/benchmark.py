#!/usr/bin/env python3
"""Scaling audit for one analytic ground-state GFN2 Hessian action."""

from __future__ import annotations

import os

for _variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np

from matrix_gfn2 import GFN2Calculator


METHANE_ANGSTROM = np.asarray(
    (
        (0.000, 0.000, 0.000),
        (0.629, 0.629, 0.629),
        (-0.629, -0.629, 0.629),
        (-0.629, 0.629, -0.629),
        (0.629, -0.629, -0.629),
    )
)


def sample(copies: int, repeats: int, separation_angstrom: float) -> dict[str, float | int]:
    atoms = ("C", "H", "H", "H", "H") * copies
    coordinates = np.vstack(
        [
            METHANE_ANGSTROM + np.asarray((separation_angstrom * copy, 0.0, 0.0))
            for copy in range(copies)
        ]
    )
    calculator = GFN2Calculator(atoms, temperature_kelvin=0.0)
    started = time.perf_counter_ns()
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    ground_seconds = (time.perf_counter_ns() - started) * 1.0e-9
    if state is None:
        raise RuntimeError("orbital state was not retained")
    started = time.perf_counter_ns()
    operator = calculator.ground_state_hessian_operator(state)
    setup_seconds = (time.perf_counter_ns() - started) * 1.0e-9
    direction = np.sin(np.arange(3 * len(atoms), dtype=float) + 0.3)
    direction /= np.linalg.norm(direction)
    operator.matvec(direction)
    timings = []
    product = None
    for _ in range(repeats):
        started = time.perf_counter_ns()
        product = operator.matvec(direction)
        timings.append((time.perf_counter_ns() - started) * 1.0e-9)
    assert product is not None
    return {
        "copies": copies,
        "atoms": len(atoms),
        "ground_state_seconds": ground_seconds,
        "operator_setup_seconds": setup_seconds,
        "hessian_action_median_seconds": statistics.median(timings),
        "product_norm_hartree_per_bohr2": float(np.linalg.norm(product)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--copies", default="1,2,4,8,16")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--separation-angstrom", type=float, default=20.0)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    records = [
        sample(int(copies), options.repeats, options.separation_angstrom)
        for copies in options.copies.split(",")
    ]
    atoms = np.asarray([record["atoms"] for record in records], dtype=float)
    actions = np.asarray(
        [record["hessian_action_median_seconds"] for record in records], dtype=float
    )
    asymptotic = atoms >= 10
    payload = {
        "schema": "matrix.gfn2.hessian_action.scaling.v1",
        "protocol": (
            "separated methane replicas; one analytic H*v after retained-orbital "
            "ground state; one thread; full SCC interaction"
        ),
        "time_exponent": float(np.polyfit(np.log(atoms), np.log(actions), 1)[0]),
        "asymptotic_time_exponent": float(
            np.polyfit(np.log(atoms[asymptotic]), np.log(actions[asymptotic]), 1)[0]
        ),
        "records": records,
    }
    output = options.output or Path(__file__).with_name("results.json")
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
