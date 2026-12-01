"""Certified numerical benchmark suite for the tunneling toolkit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

from matrix_dvr import benchmark_execution, solve_sparse_levels, sparse_laplacian_1d


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for size in (32, 64, 128):
        start = time.perf_counter()
        levels, _ = solve_sparse_levels(sparse_laplacian_1d(size, 0.1), 6)
        rows.append({"grid": size, "seconds": time.perf_counter() - start, "levels": levels.tolist()})
    payload = {"schema": "matrix.tunneling.certified_benchmark.v1", "platform": platform.platform(), "execution": benchmark_execution(size=32), "sparse_scaling": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
