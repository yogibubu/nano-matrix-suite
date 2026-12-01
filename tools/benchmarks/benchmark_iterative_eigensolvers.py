#!/usr/bin/env python3
"""Measure the MATRIX/DiagLib crossover on a reproducible matrix-free problem."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from matrix_numerics import diaglib_available, solve_symmetric_matrix_free


def problem(size: int) -> tuple[np.ndarray, object, object]:
    diagonal = np.linspace(-0.3, 2.0, size)
    factors = np.random.default_rng(719).normal(size=(size, 7)) / np.sqrt(size)

    def block(vectors: np.ndarray) -> np.ndarray:
        return diagonal[:, None] * vectors - 0.07 * factors @ (factors.T @ vectors)

    return diagonal, lambda vector: block(vector[:, None])[:, 0], block


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=(300, 1000, 3000, 10000, 30000)
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = []
    backends = ["python-davidson"]
    if diaglib_available():
        backends.append("diaglib-davidson")
    for size in args.sizes:
        diagonal, matvec, block = problem(size)
        for backend in backends:
            timings = []
            result = None
            for _ in range(args.repeats):
                start = perf_counter()
                result = solve_symmetric_matrix_free(
                    matvec,
                    diagonal,
                    roots=4,
                    block_matvec=block,
                    backend=backend,
                    tolerance=1.0e-10,
                    maximum_subspace=32,
                )
                timings.append(perf_counter() - start)
            records.append(
                {
                    "dimension": size,
                    "backend": backend,
                    "median_seconds": float(np.median(timings)),
                    "operator_batches": result.operator_batches,
                    "maximum_residual": float(np.max(result.residual_norms)),
                    "converged": result.converged,
                }
            )
    document = {"schema": "matrix-iterative-eigensolver-benchmark-v1", "records": records}
    payload = json.dumps(document, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
