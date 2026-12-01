#!/usr/bin/env python3
"""Measure the final safe optimization paths without QM calculations."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

from matrix_architect import ZaffSynthonTableRow, interpolate_synthon_parameters, normalized_zeff
from matrix_smith.periodic_estimates import parse_periodic_coordinate_estimate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--output", type=str)
    args = parser.parse_args()
    if args.iterations < 1:
        raise SystemExit("--iterations must be positive")
    rows = [
        ZaffSynthonTableRow("LCB25", f"molecule-{index}", "C_sp3", 6, 0.1 + index * 1.0e-3,
                            normalized_zeff(3.0 + index * 1.0e-3, 6), 1.0, {"k": 2.0 + index * 1.0e-3})
        for index in range(8)
    ]
    target = rows[0]
    start = perf_counter()
    for _ in range(args.iterations):
        interpolate_synthon_parameters(target, rows)
    synthon_seconds = perf_counter() - start
    line = (
        "RING NAME=ring FAMILY=RING TARGET=RING DEFINITION=FROZEN_GIC PERIODICITY=6 "
        "BARRIER_KCAL_MOL=1.0 BARRIER_CM-1=350 CENTRAL_BONDS=1-2 RING_ATOMS=1,2,3,4,5,6 "
        "SOURCES=NONE REFERENCE_VALUE_RADIAN=UNDEFINED VALUE_STATUS=UNDEFINED "
        "REFERENCE_VALUE_DEGREE=UNDEFINED COORDINATE_DOMAIN=PERIODIC_2PI SYMMETRY_NUMBER=1 "
        "PRIORITY_ATOM=NONE PERIODICITY_SOURCE=BENCHMARK BARRIER_SOURCE=BENCHMARK STATUS=DEFINED"
    )
    start = perf_counter()
    for _ in range(args.iterations):
        parse_periodic_coordinate_estimate(line)
    smith_seconds = perf_counter() - start
    payload = {
        "schema": "matrix.optimization.benchmark.v1",
        "iterations": args.iterations,
        "architect_synthon_transfer_seconds": synthon_seconds,
        "smith_periodic_parse_seconds": smith_seconds,
        "qm_calculations": 0,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
