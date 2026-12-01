#!/usr/bin/env python3
"""Benchmark CPU parallelism and report available GFN2 diagonalizer devices."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from matrix_numerics import available_diagonalizer_backends

from matrix_gfn2 import GFN2Calculator, numerical_hessian


def _timed(function):
    start = perf_counter()
    value = function()
    return value, perf_counter() - start


def run() -> dict[str, object]:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284), (-0.758602, 0.0, 0.504284))
    )
    calculator = GFN2Calculator(("O", "H", "H"))
    calculator.evaluate(coordinates)
    serial, serial_seconds = _timed(
        lambda: numerical_hessian(calculator, coordinates, workers=1)
    )
    parallel, parallel_seconds = _timed(
        lambda: numerical_hessian(calculator, coordinates, workers=None)
    )
    parallel_error = float(np.max(np.abs(serial - parallel)))
    backends = [
        {
            "name": item.name,
            "available": item.available,
            "accelerated": item.accelerated,
            "device": item.device,
            "reason": item.reason,
        }
        for item in available_diagonalizer_backends()
    ]
    gpu_available = [
        item["name"]
        for item in backends
        if item["available"] and item["accelerated"]
    ]
    speedup = serial_seconds / parallel_seconds
    return {
        "schema": "matrix.gfn2.performance-qualification.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "cpu": {
            "case": "water_equilibrium_numerical_hessian",
            "serial_seconds": serial_seconds,
            "parallel_seconds": parallel_seconds,
            "speedup": speedup,
            "parallel_max_absolute_error": parallel_error,
            "parallel_certified": speedup >= 1.5 and parallel_error <= 1.0e-12,
        },
        "diagonalization": {
            "selection": "automatic; GPU only above configured size threshold",
            "float64_required": True,
            "implemented_gpu_paths": ["cupy-cuda", "torch-cuda"],
            "available_gpu_paths": gpu_available,
            "backends": backends,
            "hardware_gpu_certified": bool(gpu_available),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["cpu"]["parallel_certified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
