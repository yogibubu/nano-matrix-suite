#!/usr/bin/env python3
"""Measure the dense/matrix-free crossover of contracted LOCK F blocks."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import statistics
import time

import numpy as np
import scipy

from matrix_rovib import (
    ElectronSpin,
    LAMRotationSurface,
    NuclearSpin,
    SpinHyperfineModel,
    solve_lam_rotation,
    solve_spin_hyperfine_lam_rotation,
)


def _timed(function, repeats: int):
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        samples.append(time.perf_counter() - start)
    return result, statistics.median(samples), samples


def _case(lam_states: int, repeats: int, workers: int) -> dict[str, object]:
    q = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=400.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=np.full((64, 1, 1), 1_200.0),
        rho=np.zeros((64, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (64, 3, 3)),
        periodic=(True,),
    )
    lam = solve_lam_rotation(
        surface,
        j_values=range(9),
        lam_state_count=lam_states,
        level_count=3 * lam_states,
        diagonalizer_backend="numpy",
    )
    model = SpinHyperfineModel(
        nuclei=(
            NuclearSpin("H-a", 1, fermi_contact_MHz=10.0),
            NuclearSpin("H-b", 1, fermi_contact_MHz=5.0),
        ),
        electron=ElectronSpin(
            two_S=1,
            isotropic_spin_rotation_MHz=30.0,
            anisotropic_spin_rotation_tensor_MHz=(8.0, -3.0, -5.0, 0.4, 0.7, -0.2),
        ),
    )
    options = dict(
        surface=surface,
        lam_result=lam,
        model=model,
        levels_per_f=8,
        workers=workers,
    )
    dense, dense_time, dense_samples = _timed(
        lambda: solve_spin_hyperfine_lam_rotation(
            **options, matrix_free=False, assembly_backend="python", diagonalizer_backend="numpy"
        ),
        repeats,
    )
    iterative, iterative_time, iterative_samples = _timed(
        lambda: solve_spin_hyperfine_lam_rotation(**options, matrix_free=True), repeats
    )
    maximum_dimension = max(len(block.basis) for block in dense.blocks)
    maximum_error = max(
        float(np.max(np.abs(left.energies_MHz - right.energies_MHz)))
        for left, right in zip(dense.blocks, iterative.blocks, strict=True)
    )
    return {
        "lam_states": lam_states,
        "maximum_f_block_dimension": maximum_dimension,
        "retained_levels_per_f": 8,
        "dense_seconds": dense_time,
        "matrix_free_seconds": iterative_time,
        "dense_samples_seconds": dense_samples,
        "matrix_free_samples_seconds": iterative_samples,
        "dense_over_matrix_free": dense_time / iterative_time,
        "maximum_eigenvalue_error_MHz": maximum_error,
        "maximum_dense_block_memory_MiB": maximum_dimension**2 * 16 / 1024**2,
        "matrix_free_maximum_scaled_residual": iterative.maximum_scaled_residual,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cases = [_case(states, args.repeats, args.workers) for states in (8, 12, 16, 24)]
    crossover = next(
        (
            int(case["maximum_f_block_dimension"])
            for case in cases
            if float(case["dense_over_matrix_free"]) > 1.0
        ),
        None,
    )
    report = {
        "schema": "matrix.lock.spin_matrix_free_crossover.v1",
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "workers": args.workers,
        "repeats": args.repeats,
        "cases": cases,
        "observed_crossover_dimension": crossover,
        "automatic_policy_minimum_dimension": 512,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(any(float(case["maximum_eigenvalue_error_MHz"]) > 2.0e-6 for case in cases))


if __name__ == "__main__":
    raise SystemExit(main())
