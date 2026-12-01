#!/usr/bin/env python3
"""Deterministic benchmark for SMITH SONIC numerical contracts."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np

from matrix_smith import metric_aware_rank, sonic_condition_diagnostics


def run_case(n_coordinates: int, n_atoms: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    b_matrix = rng.normal(size=(n_coordinates, 3 * n_atoms))
    masses = np.linspace(1.0, 20.0, n_atoms)
    started = perf_counter()
    condition = sonic_condition_diagnostics(b_matrix)
    metric = metric_aware_rank(b_matrix, masses)
    elapsed = perf_counter() - started
    return {
        "coordinates": n_coordinates,
        "atoms": n_atoms,
        "seed": seed,
        "elapsed_seconds": elapsed,
        "cartesian_rank": condition["rank"],
        "metric_rank": metric.rank,
        "cartesian_condition": condition["condition_number"],
        "metric_condition": metric.condition_number,
        "status": condition["status"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[6, 12, 24])
    parser.add_argument("--seed", type=int, default=20260814)
    args = parser.parse_args()
    records = tuple(run_case(size, max(2, size // 2 + 1), args.seed + index) for index, size in enumerate(args.sizes))
    print(json.dumps({"schema": "matrix.smith.contract_benchmark.v1", "cases": records}, indent=2))


if __name__ == "__main__":
    main()
