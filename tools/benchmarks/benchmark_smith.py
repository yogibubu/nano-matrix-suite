#!/usr/bin/env python3
"""Benchmark construction of a SMITH GIC definition from an xyzin file."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import time

from matrix_smith import build_gic_definition_from_xyzin


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyzin", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        build_gic_definition_from_xyzin(args.xyzin)
        times.append(time.perf_counter() - start)
    print(
        json.dumps(
            {
                "schema": "matrix.smith.benchmark.v1",
                "machine": platform.machine(),
                "seconds": times,
                "mean_seconds": sum(times) / len(times),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
