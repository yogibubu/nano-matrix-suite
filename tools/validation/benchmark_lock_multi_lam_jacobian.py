#!/usr/bin/env python3
"""Profile serial and parallel analytic LOCK multi-LAM Jacobians."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import time

import numpy as np

from matrix_rovib import LAMRotationSurface, solve_lam_rotation
from matrix_rovib.lam_fit import (
    _apply_lam_variables,
    _lam_observation,
    _lam_operator_response_jacobian,
    _lam_variable,
)


def _problem():
    size = 12
    q = np.arange(size, dtype=float) * 2.0 * np.pi / size
    shape = (size, size)
    potential = 180.0 * (2.0 - np.cos(3.0 * q[:, None]) - np.cos(3.0 * q[None, :]))
    potential += 12.0 * np.cos(3.0 * q[:, None]) * np.cos(3.0 * q[None, :])
    F = np.zeros(shape + (2, 2))
    F[..., 0, 0], F[..., 1, 1] = 720.0, 810.0
    F[..., 0, 1] = F[..., 1, 0] = 18.0
    rho = np.zeros(shape + (3, 2))
    rho[..., 0, 0], rho[..., 0, 1] = 0.035, 0.031
    rho[..., 1, 0], rho[..., 1, 1] = 0.011, -0.011
    R = np.broadcast_to(np.diag([10_200.0, 6_100.0, 4_200.0]), shape + (3, 3)).copy()
    surface = LAMRotationSurface(
        coordinates=(q, q), potential_MHz=potential, F_MHz=F, rho=rho, R_MHz=R,
        periodic=(True, True), labels=("top-1", "top-2"), lam_symmetry_orders=(3, 3),
    )
    raw_variables = [
        {"path": "potential.scale", "initial": 1.0, "scale": 0.05},
        {"path": "F.scale", "initial": 1.0, "scale": 0.05},
        {"path": "rho.scale", "initial": 1.0, "scale": 0.05},
        {"path": "R.0.0.scale", "initial": 1.0, "scale": 0.02},
        {"path": "R.1.1.scale", "initial": 1.0, "scale": 0.02},
        {"path": "R.2.2.scale", "initial": 1.0, "scale": 0.02},
        {"path": "potential.fourier.cos,cos.3,3", "initial": 0.0, "scale": 5.0},
        {"path": "F.fourier.cos,constant.3,0.0.0", "initial": 0.0, "scale": 5.0},
        {"path": "rho.fourier.cos,constant.3,0.0.0", "initial": 0.0, "scale": 0.005},
        {"path": "R.fourier.cos,constant.3,0.0.0", "initial": 0.0, "scale": 20.0},
    ]
    variables = tuple(
        _lam_variable(item, surface, index) for index, item in enumerate(raw_variables)
    )
    values = np.asarray([item["initial"] for item in variables])
    fitted = _apply_lam_variables(surface, variables, values)
    solved = solve_lam_rotation(
        fitted, j_values=range(5), lam_state_count=27, level_count=180,
        assembly_backend="compiled", diagonalizer_backend="scipy", workers=4,
    )
    observations = []
    for index in range(36):
        Jl, Ju = index % 4, (index % 4) + 1
        il = (3 * index + 1) % min(50, len(solved.blocks[Jl].levels))
        iu = (5 * index + 2) % min(80, len(solved.blocks[Ju].levels))
        frequency = abs(
            solved.blocks[Ju].energies_MHz[iu] - solved.blocks[Jl].energies_MHz[il]
        )
        lower, upper = (Jl, il), (Ju, iu)
        if solved.blocks[Ju].energies_MHz[iu] < solved.blocks[Jl].energies_MHz[il]:
            lower, upper = upper, lower
        observations.append(
            _lam_observation(
                {
                    "label": f"profile-{index}", "frequency_MHz": frequency,
                    "uncertainty_MHz": 0.1,
                    "lower": {"J": lower[0], "reference_index": lower[1]},
                    "upper": {"J": upper[0], "reference_index": upper[1]},
                },
                index,
            )
        )
    return fitted, variables, values, solved, tuple(observations)


def _timed(problem, workers, repeats):
    surface, variables, values, solved, observations = problem
    timings, jacobian = [], None
    for _ in range(repeats):
        started = time.perf_counter()
        jacobian = _lam_operator_response_jacobian(
            surface, solved, variables, values, observations, {},
            response_states=27, workers=workers,
        )
        timings.append(time.perf_counter() - started)
    return np.asarray(jacobian), timings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.workers < 2 or args.repeats < 1:
        raise ValueError("workers must be at least two and repeats positive")
    problem = _problem()
    serial, serial_times = _timed(problem, 1, args.repeats)
    parallel, parallel_times = _timed(problem, args.workers, args.repeats)
    serial_best, parallel_best = min(serial_times), min(parallel_times)
    parity = float(np.max(np.abs(serial - parallel)))
    report = {
        "schema": "matrix.lock.multi_lam_jacobian_performance.v1",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "configuration": {
            "grid_shape": list(problem[0].grid_shape), "j_max": 4,
            "lam_states": 27, "response_states": 27,
            "variables": len(problem[1]), "observations": len(problem[4]),
            "parallel_workers": args.workers, "repeats": args.repeats,
            "hellmann_feynman": "batched auto backend",
        },
        "timings_seconds": {"serial": serial_times, "parallel": parallel_times},
        "best_parallel_speedup": serial_best / parallel_best,
        "parity": {"maximum_jacobian_difference": parity},
    }
    report["accepted"] = bool(parity < 1.0e-8 and serial_best / parallel_best > 1.0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"multi-LAM Jacobian: serial={serial_best:.3f}s, parallel={parallel_best:.3f}s, "
        f"speedup={serial_best / parallel_best:.2f}x, parity={parity:.3e}, "
        f"accepted={report['accepted']}"
    )
    return 1 if args.check and not report["accepted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
