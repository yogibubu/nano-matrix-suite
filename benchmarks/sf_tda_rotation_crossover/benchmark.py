#!/usr/bin/env python3
"""Measure the dense/full versus certified-local SF-TDA Z-vector crossover."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np

from matrix_gfn2 import (
    SparseSymmetricMatrix,
    build_localized_rotation_space,
    certify_localized_z_vector,
    matrix_free_sparse_z_vector,
)


def sample(nmo: int, repeats: int, certify: bool) -> dict[str, object]:
    coefficients = np.eye(nmo)
    energies = np.linspace(-1.5, 1.5, nmo) + 1.0e-6 * np.arange(nmo) ** 2
    occupations = np.zeros(nmo)
    occupations[: nmo // 2] = 2.0
    coordinates = np.column_stack((1.5 * np.arange(nmo), np.zeros((nmo, 2))))
    rows = np.arange(nmo, dtype=np.int64)
    columns = rows.copy()
    full_left, full_right = np.triu_indices(nmo, 1)
    source = np.zeros((1, len(full_left)))
    source[0, full_right == full_left + 1] = 1.0e-3
    metric = np.zeros((1, nmo, nmo))
    space = build_localized_rotation_space(
        coefficients,
        np.arange(nmo),
        coordinates,
        cutoff_bohr=1.6,
        tail_tolerance=0.0,
    )
    keys = full_left.astype(np.int64) * nmo + full_right
    local_keys = space.left.astype(np.int64) * nmo + space.right
    local_positions = np.searchsorted(keys, local_keys)

    def zero_kernel(matrix):
        return SparseSymmetricMatrix(
            matrix.size, matrix.rows, matrix.columns, np.zeros_like(matrix.values)
        )

    def run(local: bool):
        return matrix_free_sparse_z_vector(
            coefficients,
            energies,
            occupations,
            source[:, local_positions] if local else source,
            metric,
            rows,
            columns,
            zero_kernel,
            rotation_space=space if local else None,
            tolerance=1.0e-12,
        )

    run(False)
    run(True)
    full_times = []
    local_times = []
    local_result = None
    for _ in range(repeats):
        started = time.perf_counter_ns()
        run(False)
        full_times.append((time.perf_counter_ns() - started) * 1.0e-9)
        started = time.perf_counter_ns()
        local_result = run(True)
        local_times.append((time.perf_counter_ns() - started) * 1.0e-9)
    certificate_seconds = None
    certificate = None
    if certify:
        started = time.perf_counter_ns()
        certificate = certify_localized_z_vector(
            coefficients,
            energies,
            occupations,
            source,
            local_result,
            rows,
            columns,
            zero_kernel,
            error_tolerance=1.0e-10,
        )[0]
        certificate_seconds = (time.perf_counter_ns() - started) * 1.0e-9
    full_median = statistics.median(full_times)
    local_median = statistics.median(local_times)
    return {
        "orbitals": nmo,
        "full_rotations": len(full_left),
        "local_rotations": space.size,
        "full_median_seconds": full_median,
        "local_median_seconds": local_median,
        "speedup": full_median / local_median,
        "certificate_seconds": certificate_seconds,
        "certificate_qualified": None if certificate is None else certificate.qualified,
        "certificate_error_bound": None if certificate is None else certificate.z_error_bound,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="16,24,32,48,64,96")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--certify-through", type=int, default=32)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "1"
    sizes = tuple(int(value) for value in options.sizes.split(","))
    records = []
    for size in sizes:
        record = sample(size, options.repeats, size <= options.certify_through)
        records.append(record)
        print(
            f"{size:4d} MOs  {record['full_rotations']:6d}/{record['local_rotations']:5d} "
            f"rotations  full={record['full_median_seconds']:.6f}s "
            f"local={record['local_median_seconds']:.6f}s "
            f"speedup={record['speedup']:.2f}x",
            flush=True,
        )
    payload = {
        "schema": "matrix.sf_tda.rotation_crossover.v1",
        "host": os.uname().nodename,
        "threads": 1,
        "repeats": options.repeats,
        "records": records,
    }
    output = options.output or Path(__file__).with_name("results.json")
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
