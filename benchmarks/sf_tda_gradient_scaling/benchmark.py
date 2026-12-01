#!/usr/bin/env python3
"""Audit localized SF-TDA gradient-adjoint time and memory scaling."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

import numpy as np

from matrix_gfn2 import (
    SparseOrbitalCoefficients,
    SparseOrbitalMetricBatch,
    SparseSymmetricMatrix,
    build_localized_rotation_space,
    matrix_free_sparse_z_vector,
)


def _maximum_rss_mib() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Darwin reports bytes; Linux reports KiB.
    return value / (1024.0**2 if sys.platform == "darwin" else 1024.0)


def sample(size: int, repeats: int) -> dict[str, float | int]:
    coefficients = SparseOrbitalCoefficients(
        size,
        np.arange(size + 1, dtype=np.int64),
        np.arange(size, dtype=np.int64),
        np.ones(size),
    )
    energies = np.linspace(-1.5, 1.5, size) + 1.0e-6 * np.arange(size) ** 2
    occupations = np.zeros(size)
    occupations[: size // 2] = 2.0
    coordinates = np.column_stack((1.5 * np.arange(size), np.zeros((size, 2))))
    rows = np.arange(size, dtype=np.int64)
    columns = rows.copy()
    preparation_started = time.perf_counter_ns()
    space = build_localized_rotation_space(
        coefficients,
        np.arange(size),
        coordinates,
        cutoff_bohr=1.6,
        tail_tolerance=0.0,
    )
    preparation_seconds = (time.perf_counter_ns() - preparation_started) * 1.0e-9
    source = np.full((1, space.size), 1.0e-4)
    metric = SparseOrbitalMetricBatch(np.zeros((1, space.size)), np.zeros((1, size)))

    def zero_kernel(matrix):
        return SparseSymmetricMatrix(
            matrix.size, matrix.rows, matrix.columns, np.zeros_like(matrix.values)
        )

    def evaluate():
        return matrix_free_sparse_z_vector(
            coefficients,
            energies,
            occupations,
            source,
            metric,
            rows,
            columns,
            zero_kernel,
            rotation_space=space,
            tolerance=1.0e-12,
        )

    evaluate()
    timings = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter_ns()
        result = evaluate()
        timings.append((time.perf_counter_ns() - started) * 1.0e-9)
    assert result is not None
    return {
        "orbitals": size,
        "local_rotations": space.size,
        "orbital_coefficient_nonzeros": int(len(coefficients.values)),
        "metric_nonzeros": int(metric.pair_values.size + metric.diagonal_values.size),
        "median_seconds": statistics.median(timings),
        "preparation_seconds": preparation_seconds,
        "total_seconds": preparation_seconds + statistics.median(timings),
        "maximum_rss_mib": _maximum_rss_mib(),
        "iterations": int(np.max(result.iterations, initial=0)),
        "residual_hartree": float(np.max(result.residual_norms, initial=0.0)),
    }


def _worker(size: int, repeats: int) -> int:
    print(json.dumps(sample(size, repeats), sort_keys=True), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="64,96,128,192,256,384,512,768")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=int)
    options = parser.parse_args()
    if options.worker is not None:
        return _worker(options.worker, options.repeats)
    environment = os.environ.copy()
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        environment[variable] = "1"
    records = []
    for size in (int(value) for value in options.sizes.split(",")):
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                str(size),
                "--repeats",
                str(options.repeats),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        record = json.loads(completed.stdout.splitlines()[-1])
        records.append(record)
        print(record, flush=True)
    sizes = np.asarray([record["orbitals"] for record in records], dtype=float)
    timings = np.asarray([record["median_seconds"] for record in records])
    total = np.asarray([record["total_seconds"] for record in records])
    memory = np.asarray([record["maximum_rss_mib"] for record in records])
    sparse_workspace = np.asarray(
        [record["orbital_coefficient_nonzeros"] + record["metric_nonzeros"] for record in records],
        dtype=float,
    )
    asymptotic = sizes >= 256
    payload = {
        "schema": "matrix.sf_tda.gradient_scaling.v1",
        "protocol": "fixed local environment; nearest-neighbour rotations; one thread",
        "time_exponent": float(np.polyfit(np.log(sizes), np.log(timings), 1)[0]),
        "total_time_exponent": float(np.polyfit(np.log(sizes), np.log(total), 1)[0]),
        "asymptotic_time_exponent": float(
            np.polyfit(np.log(sizes[asymptotic]), np.log(timings[asymptotic]), 1)[0]
        ),
        "asymptotic_total_time_exponent": float(
            np.polyfit(np.log(sizes[asymptotic]), np.log(total[asymptotic]), 1)[0]
        ),
        "memory_exponent": float(np.polyfit(np.log(sizes), np.log(memory), 1)[0]),
        "sparse_workspace_exponent": float(
            np.polyfit(np.log(sizes), np.log(sparse_workspace), 1)[0]
        ),
        "records": records,
    }
    output = options.output or Path(__file__).with_name("results.json")
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
