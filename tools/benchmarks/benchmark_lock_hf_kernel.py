#!/usr/bin/env python3
"""Benchmark the compiled LOCK Hellmann--Feynman kernel on sparse fit operators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "packages").glob("*/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from matrix_rovib import hellmann_feynman_diagonal  # noqa: E402


DEFAULT_OUTPUT = ROOT / "docs/reports/lock_hf_kernel_performance_20261015.json"


def benchmark(*, basis: int = 256, states: int = 128, parameters: int = 32,
              nonzero_diagonal: int = 20, repeats: int = 7) -> dict[str, object]:
    rng = np.random.default_rng(20261015)
    vectors = rng.normal(size=(basis, states)) + 1j * rng.normal(size=(basis, states))
    vectors = np.linalg.qr(vectors)[0]
    operators = np.zeros((parameters, basis, basis), dtype=complex)
    for parameter in range(parameters):
        locations = rng.choice(basis, size=nonzero_diagonal, replace=False)
        operators[parameter, locations, locations] = rng.normal(size=nonzero_diagonal)
    timings: dict[str, float] = {}
    results = {}
    for backend in ("python", "compiled"):
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            results[backend] = hellmann_feynman_diagonal(
                vectors, operators, backend=backend
            )
            samples.append(time.perf_counter() - start)
        timings[backend] = statistics.median(samples[2:])
    error = float(np.max(np.abs(results["python"] - results["compiled"])))
    return {
        "schema": "matrix.lock.hf_kernel_benchmark.v1",
        "platform": {"system": platform.system(), "machine": platform.machine(),
                     "python": platform.python_version()},
        "workload": {"basis": basis, "states": states, "parameters": parameters,
                     "nonzero_diagonal_per_operator": nonzero_diagonal},
        "median_wall_seconds": timings,
        "compiled_speedup": timings["python"] / timings["compiled"],
        "maximum_absolute_error": error,
        "status": "pass" if error < 1.0e-10 else "fail",
        "scope": "sparse effective-Hamiltonian derivative operators used by LOCK fits"
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return int(args.check and result["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
