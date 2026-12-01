#!/usr/bin/env python3
"""Benchmark the persistent rigid-water Lennard-Jones E+G hot loop."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_mifune import Tip3pFbMifuneEvaluator  # noqa: E402


def _oxygen_lattice(count: int) -> np.ndarray:
    side = int(np.ceil(count ** (1.0 / 3.0)))
    grid = np.indices((side, side, side)).reshape(3, -1).T[:count]
    coordinates = 5.6 * np.asarray(grid, dtype=float)
    return coordinates - np.mean(coordinates, axis=0)


def _evaluator(count: int) -> Tip3pFbMifuneEvaluator:
    return Tip3pFbMifuneEvaluator(
        count,
        np.asarray((100.0, 100.0, 100.0)),
        maximum_degree=0,
        fmm_minimum_sites=10**9,
        require_fmm_for_large_systems=False,
        molecular_boundary=False,
    )


def _measure(
    evaluator: Tip3pFbMifuneEvaluator,
    coordinates: np.ndarray,
    backend: str,
    repeats: int,
) -> tuple[float, float, np.ndarray]:
    os.environ["MATRIX_NUMERICAL_BACKEND"] = backend
    evaluator._oxygen_lj(coordinates)
    started = time.perf_counter()
    result = None
    for _ in range(repeats):
        result = evaluator._oxygen_lj(coordinates)
    elapsed = time.perf_counter() - started
    assert result is not None
    return elapsed / repeats, result[0], result[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--waters", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--minimum-speedup", type=float, default=1.20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.waters < 8 or args.repeats < 1:
        raise SystemExit("benchmark requires at least 8 waters and one repeat")

    coordinates = _oxygen_lattice(args.waters)
    python_evaluator = _evaluator(args.waters)
    native_evaluator = _evaluator(args.waters)
    original_backend = os.environ.get("MATRIX_NUMERICAL_BACKEND")
    try:
        python_seconds, python_energy, python_gradient = _measure(
            python_evaluator, coordinates, "python", args.repeats
        )
        native_seconds, native_energy, native_gradient = _measure(
            native_evaluator, coordinates, "compiled", args.repeats
        )
    finally:
        if original_backend is None:
            os.environ.pop("MATRIX_NUMERICAL_BACKEND", None)
        else:
            os.environ["MATRIX_NUMERICAL_BACKEND"] = original_backend

    energy_error = abs(native_energy - python_energy)
    gradient_error = float(np.max(np.abs(native_gradient - python_gradient)))
    speedup = python_seconds / native_seconds
    passed = (
        energy_error < 2.0e-13
        and gradient_error < 2.0e-13
        and speedup >= args.minimum_speedup
    )
    payload = {
        "schema": "matrix.mifune.tip3p_lj_benchmark.v1",
        "passed": passed,
        "waters": args.waters,
        "candidate_pairs": len(native_evaluator.oxygen_pairs.candidate_pairs),
        "active_pairs": native_evaluator.last_lj_pair_count,
        "repeats": args.repeats,
        "python_seconds_per_evaluation": python_seconds,
        "native_seconds_per_evaluation": native_seconds,
        "speedup": speedup,
        "maximum_energy_error_hartree": energy_error,
        "maximum_gradient_error_hartree_per_bohr": gradient_error,
        "native_backend": native_evaluator.lj_backend,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
