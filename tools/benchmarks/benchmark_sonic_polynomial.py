#!/usr/bin/env python3
"""Benchmark the BLAS-backed SONIC polynomial E/G/H kernel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_zaff.sonic_runtime import evaluate_zaff_sonic_polynomial  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", type=int, nargs="+", default=(32, 64, 128))
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    rows = []
    for count in args.coordinates:
        rng = np.random.default_rng(20260726 + count)
        displacement = rng.normal(0.0, 0.03, count)
        quadratic = rng.normal(0.0, 0.02, (count, count))
        quadratic = quadratic.T @ quadratic + np.eye(count)
        cubic = rng.normal(0.0, 0.01, (count, count))
        quartic = rng.normal(0.0, 0.02, count)
        callback = lambda: evaluate_zaff_sonic_polynomial(
            displacement,
            quadratic,
            cubic,
            quartic,
        )
        callback()
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            callback()
            samples.append(time.perf_counter() - start)
        rows.append(
            {
                "coordinates": count,
                "seconds": statistics.median(samples),
            }
        )
    print(
        json.dumps(
            {
                "schema": "matrix.zaff.sonic-polynomial-benchmark.v1",
                "rows": rows,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
