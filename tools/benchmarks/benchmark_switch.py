#!/usr/bin/env python3
"""Benchmark SWITCH parsing and Cartesian seeding without external toolkits."""

from __future__ import annotations

import argparse
import json
from statistics import median
from time import perf_counter

from matrix_switch import build_cartesian_seed, parse_smiles


def _measure(function, repeats: int) -> tuple[float, ...]:
    values = []
    for _ in range(repeats):
        start = perf_counter()
        function()
        values.append(perf_counter() - start)
    return tuple(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=(64, 256, 512, 1000))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    report = {
        "schema": "matrix.switch.benchmark.v1",
        "systems": [],
    }
    for size in args.sizes:
        smiles = "C" * int(size)
        graph = parse_smiles(smiles)
        parse_times = _measure(lambda: parse_smiles(smiles), args.repeats)
        seed_times = _measure(lambda: build_cartesian_seed(graph), args.repeats)
        geometry = build_cartesian_seed(graph)
        report["systems"].append(
            {
                "heavy_atoms": int(size),
                "total_atoms": geometry.natoms,
                "layout": geometry.metadata["cartesian_seed"],
                "cached_parse_median_seconds": median(parse_times),
                "seed_median_seconds": median(seed_times),
            }
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
