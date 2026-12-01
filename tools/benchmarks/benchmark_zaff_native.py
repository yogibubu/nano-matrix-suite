#!/usr/bin/env python3
"""Benchmark the Python and compiled ZAFF Gaussian electrostatic kernels."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time

import numpy as np

from matrix_zaff import native_zaff_build_info
from matrix_zaff.nonbonded import (
    PersistentGaussianElectrostaticOperator,
    electrostatic_energy_gradient,
    electrostatic_hessian_vector_product,
)


def _timed(function, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", type=int, default=384)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260726)
    arguments = parser.parse_args()
    if arguments.atoms < 2 or arguments.repeats < 1:
        parser.error("atoms must be at least two and repeats must be positive")

    rng = np.random.default_rng(arguments.seed)
    coordinates = rng.uniform(-25.0, 25.0, size=(arguments.atoms, 3))
    charges = rng.normal(0.0, 0.3, size=arguments.atoms)
    charges -= np.mean(charges)
    numbers = rng.choice(np.asarray((1, 6, 7, 8)), size=arguments.atoms)
    direction = rng.normal(0.0, 0.05, size=(arguments.atoms, 3))

    timings: dict[str, dict[str, float]] = {}
    for backend in ("python", "compiled"):
        os.environ["MATRIX_NUMERICAL_BACKEND"] = backend
        operator = PersistentGaussianElectrostaticOperator(
            charges, numbers, backend="direct"
        )
        operations = {
            "energy": lambda: operator.energy(coordinates),
            "energy_gradient": lambda: electrostatic_energy_gradient(
                coordinates,
                charges,
                atomic_numbers=numbers,
                backend="direct",
            ),
            "hessian_vector": lambda: electrostatic_hessian_vector_product(
                coordinates,
                charges,
                direction,
                atomic_numbers=numbers,
                backend="direct",
            ),
        }
        for operation in operations.values():
            operation()
        timings[backend] = {
            name: _timed(operation, arguments.repeats)
            for name, operation in operations.items()
        }

    result = {
        "schema": "matrix.zaff.native-benchmark.v1",
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "atoms": arguments.atoms,
        "repeats": arguments.repeats,
        "native": native_zaff_build_info(),
        "seconds": timings,
        "speedup": {
            name: timings["python"][name] / timings["compiled"][name]
            for name in timings["python"]
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
