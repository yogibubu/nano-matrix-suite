#!/usr/bin/env python3
"""Scaling audit for repeated projected-TDA solvent-charge frames."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np

from matrix_gfn2 import ProjectedChargeTDAReference, evaluate_projected_charge_tda


def _points(count: int) -> np.ndarray:
    index = np.arange(count, dtype=float) + 0.5
    golden = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - 2.0 * index / count
    radius = 12.0 + 0.002 * index
    transverse = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return radius[:, None] * np.column_stack(
        (transverse * np.cos(golden * index), transverse * np.sin(golden * index), z)
    )


def _potential(
    qm_coordinates: np.ndarray, points: np.ndarray, charges: np.ndarray
) -> np.ndarray:
    distances = np.linalg.norm(qm_coordinates[:, None, :] - points[None, :, :], axis=2)
    return (1.0 / distances) @ charges


def sample(count: int, repeats: int) -> dict[str, float | int]:
    rng = np.random.default_rng(20260927)
    qm_coordinates = np.column_stack(
        (1.45 * np.arange(8, dtype=float), np.zeros(8), np.zeros(8))
    )
    reference_points = _points(count)
    charges = np.where(np.arange(count) % 2 == 0, 0.35, -0.35)
    roots = 4
    raw = rng.normal(scale=0.025, size=(8, roots, roots))
    operators = 0.5 * (raw + raw.swapaxes(-1, -2))
    reference = ProjectedChargeTDAReference(
        qm_coordinates,
        charges,
        reference_points,
        _potential(qm_coordinates, reference_points, charges),
        np.linspace(0.10, 0.22, roots),
        operators,
    )
    frame = reference_points.copy()
    frame[:, 0] += 0.015 * np.sin(np.arange(count, dtype=float))
    evaluate_projected_charge_tda(reference, frame)
    timings = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter_ns()
        result = evaluate_projected_charge_tda(reference, frame)
        timings.append((time.perf_counter_ns() - started) * 1.0e-9)
    assert result is not None
    return {
        "point_charges": count,
        "qm_atoms": len(qm_coordinates),
        "retained_roots": roots,
        "median_seconds": statistics.median(timings),
        "gradient_values": int(result.point_charge_gradients_hartree_per_bohr.size),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="128,256,512,1024,2048,4096,8192,16384")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(variable, "1")
    records = [sample(int(size), options.repeats) for size in options.sizes.split(",")]
    counts = np.asarray([record["point_charges"] for record in records], dtype=float)
    timings = np.asarray([record["median_seconds"] for record in records], dtype=float)
    asymptotic = counts >= 512
    payload = {
        "schema": "matrix.projected_tda_embedding.scaling.v1",
        "protocol": (
            "fixed 8-atom QM region and four-root projected manifold; analytic "
            "point-charge gradients materialized; one thread"
        ),
        "time_exponent": float(np.polyfit(np.log(counts), np.log(timings), 1)[0]),
        "asymptotic_time_exponent": float(
            np.polyfit(np.log(counts[asymptotic]), np.log(timings[asymptotic]), 1)[0]
        ),
        "records": records,
    }
    output = options.output or Path(__file__).with_name("results.json")
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
