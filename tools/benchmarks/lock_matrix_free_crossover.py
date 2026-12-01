#!/usr/bin/env python3
"""Measure dense versus matrix-free LOCK crossover points."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import scipy

from matrix_rovib import LAMRotationSurface, solve_lam_basis, solve_lam_rotation


def _surface_1d(size: int) -> LAMRotationSurface:
    q = np.arange(size, dtype=float) * (2.0 * np.pi / size)
    return LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=350.0 * (1.0 - np.cos(3.0 * q)),
        F_MHz=(1100.0 + 40.0 * np.cos(3.0 * q))[:, None, None],
        rho=np.column_stack((0.14 + 0.01 * np.cos(3.0 * q), np.zeros((size, 2))))[:, :, None],
        R_MHz=np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), (size, 3, 3)),
        periodic=(True,),
        torsional_symmetry_order=1,
    )


def _surface_2d(side: int) -> LAMRotationSurface:
    q = np.arange(side, dtype=float) * (2.0 * np.pi / side)
    x = np.linspace(-0.8, 0.8, side)
    shape = (side, side)
    potential = 250.0 * (1.0 - np.cos(2.0 * q[:, None])) + 600.0 * x[None, :] ** 2
    F = np.broadcast_to(np.asarray([[900.0, 18.0], [18.0, 420.0]]), shape + (2, 2))
    rho = np.zeros(shape + (3, 2))
    rho[..., 0, 0] = 0.11
    rho[..., 1, 1] = 0.025
    R = np.broadcast_to(np.diag([10_000.0, 6_000.0, 4_000.0]), shape + (3, 3))
    return LAMRotationSurface(
        coordinates=(q, x),
        potential_MHz=potential,
        F_MHz=F,
        rho=rho,
        R_MHz=R,
        periodic=(True, False),
    )


def _timed(function, repeats: int):
    values = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        values.append(time.perf_counter() - start)
    return result, float(statistics.median(values)), values


def _basis_case(surface: LAMRotationSurface, states: int, repeats: int) -> dict[str, object]:
    dense, dense_time, dense_samples = _timed(
        lambda: solve_lam_basis(surface, state_count=states, diagonalizer_backend="numpy"),
        repeats,
    )
    iterative, iterative_time, iterative_samples = _timed(
        lambda: solve_lam_basis(surface, state_count=states, diagonalizer_backend="arpack"),
        repeats,
    )
    grid_size = int(np.prod(surface.grid_shape))
    return {
        "grid_shape": list(surface.grid_shape),
        "dimension": grid_size,
        "retained_states": states,
        "dense_seconds": dense_time,
        "matrix_free_seconds": iterative_time,
        "dense_samples_seconds": dense_samples,
        "matrix_free_samples_seconds": iterative_samples,
        "dense_over_matrix_free": dense_time / iterative_time,
        "maximum_eigenvalue_error_MHz": float(
            np.max(np.abs(dense.energies_MHz - iterative.energies_MHz))
        ),
        "dense_matrix_memory_MiB": grid_size * grid_size * 16 / (1024**2),
    }


def _coupled_case(J: int, repeats: int) -> dict[str, object]:
    surface = _surface_1d(192)
    options = dict(
        surface=surface,
        j_values=(J,),
        lam_state_count=48,
        level_count=24,
    )
    dense, dense_time, dense_samples = _timed(
        lambda: solve_lam_rotation(
            **options,
            assembly_backend="compiled",
            diagonalizer_backend="scipy",
        ),
        repeats,
    )
    iterative, iterative_time, iterative_samples = _timed(
        lambda: solve_lam_rotation(**options, diagonalizer_backend="arpack"),
        repeats,
    )
    dimension = 48 * (2 * J + 1)
    return {
        "J": J,
        "dimension": dimension,
        "retained_levels": 24,
        "dense_seconds": dense_time,
        "matrix_free_seconds": iterative_time,
        "dense_samples_seconds": dense_samples,
        "matrix_free_samples_seconds": iterative_samples,
        "dense_over_matrix_free": dense_time / iterative_time,
        "maximum_eigenvalue_error_MHz": float(
            np.max(
                np.abs(dense.blocks[J].energies_MHz[:24] - iterative.blocks[J].energies_MHz[:24])
            )
        ),
        "dense_matrix_memory_MiB": dimension * dimension * 16 / (1024**2),
    }


def _first_faster(cases: list[dict[str, object]]) -> int | None:
    for case in cases:
        if float(case["dense_over_matrix_free"]) > 1.0:
            return int(case["dimension"])
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        raise ValueError("repeats must be positive")
    primitive_1d = [
        _basis_case(_surface_1d(size), 12, arguments.repeats)
        for size in (256, 512, 1024, 1536, 2048)
    ]
    primitive_2d = [
        _basis_case(_surface_2d(side), 12, arguments.repeats) for side in (12, 16, 20, 24)
    ]
    coupled = [_coupled_case(J, arguments.repeats) for J in (3, 7, 11, 15)]
    report = {
        "schema": "matrix.lock.matrix_free_crossover.v1",
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "repeats": arguments.repeats,
        "primitive_1d": primitive_1d,
        "primitive_2d": primitive_2d,
        "coupled": coupled,
        "observed_crossover_dimension": {
            "primitive_1d": _first_faster(primitive_1d),
            "primitive_2d": _first_faster(primitive_2d),
            "coupled": _first_faster(coupled),
        },
        "current_auto_policy": {
            "primitive_1d_min_dimension": 2048,
            "primitive_multidimensional_min_dimension": 512,
            "primitive_max_states": 128,
            "primitive_max_fraction": 0.25,
            "coupled_min_dimension": 1024,
            "coupled_max_fraction": 1.0 / 3.0,
        },
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(report, indent=2) + "\n")
    print(arguments.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
