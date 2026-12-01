#!/usr/bin/env python3
"""Benchmark compact-support SMITH torsion Wilson rows."""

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

from matrix_smith.models import GICPrimitive  # noqa: E402
from matrix_smith.numerics import (  # noqa: E402
    _dual_b_row,
    _local_valence_b_row,
)


def _timed(callback, repeats: int) -> float:
    callback()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        callback()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", type=int, default=128)
    parser.add_argument("--torsions", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    indices = np.arange(args.atoms, dtype=float)
    coordinates = np.column_stack(
        (
            1.3 * indices,
            0.45 * np.sin(0.7 * indices),
            0.35 * np.cos(0.4 * indices),
        )
    )
    primitives = tuple(
        GICPrimitive(
            f"D{index + 1:04d}",
            f"Tors{index + 1:04d}",
            "TORSION",
            "D",
            (index + 1, index + 2, index + 3, index + 4),
        )
        for index in range(min(args.torsions, args.atoms - 3))
    )

    def compact():
        return tuple(
            _local_valence_b_row(primitive, coordinates)
            for primitive in primitives
        )

    def full_dual():
        return tuple(
            _dual_b_row(primitive, coordinates)
            for primitive in primitives
        )

    compact_rows = compact()
    dual_rows = full_dual()
    maximum_error = max(
        float(np.max(np.abs(left - right)))
        for left, right in zip(compact_rows, dual_rows, strict=True)
    )
    compact_seconds = _timed(compact, args.repeats)
    dual_seconds = _timed(full_dual, args.repeats)
    print(
        json.dumps(
            {
                "schema": "matrix.smith.coordinate-benchmark.v1",
                "atoms": args.atoms,
                "torsions": len(primitives),
                "compact_seconds": compact_seconds,
                "full_dual_seconds": dual_seconds,
                "speedup": dual_seconds / compact_seconds,
                "maximum_absolute_error": maximum_error,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
