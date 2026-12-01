#!/usr/bin/env python3
"""Measure independent-gradient parallelism for a numerical Hessian."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from matrix_gfn2 import GFN2Calculator, build_sycart_hessian_plan, sycart_numerical_hessian


def water_symmetry_adapted_basis(coordinates: np.ndarray) -> np.ndarray:
    def values(x: np.ndarray) -> np.ndarray:
        left = x[1] - x[0]
        right = x[2] - x[0]
        lengths = np.asarray((np.linalg.norm(left), np.linalg.norm(right)))
        angle = np.arccos(np.dot(left, right) / np.prod(lengths))
        return np.asarray(((lengths[0] + lengths[1]) / np.sqrt(2.0), angle,
                           (lengths[0] - lengths[1]) / np.sqrt(2.0)))

    rows = np.zeros((3, 9))
    flat = coordinates.reshape(-1)
    for column in range(9):
        positive = flat.copy()
        negative = flat.copy()
        positive[column] += 1.0e-5
        negative[column] -= 1.0e-5
        rows[:, column] = (
            values(positive.reshape(3, 3)) - values(negative.reshape(3, 3))
        ) / 2.0e-5
    centered = coordinates - np.mean(coordinates, axis=0, keepdims=True)
    rigid = np.zeros((9, 6))
    rigid[:, :3] = np.tile(np.eye(3), (3, 1))
    for atom, vector in enumerate(centered):
        offset = 3 * atom
        rigid[offset:offset + 3, 3:] = np.asarray(
            ((0.0, -vector[2], vector[1]),
             (vector[2], 0.0, -vector[0]),
             (-vector[1], vector[0], 0.0))
        )
    _, singular, vh = np.linalg.svd(rigid.T, full_matrices=True)
    rank = np.count_nonzero(singular > singular[0] * 1.0e-12)
    rigid_basis = vh[:rank].T
    return np.linalg.qr((np.eye(9) - rigid_basis @ rigid_basis.T) @ rows.T)[0]


def main() -> None:
    # Keep the inner integral/gradient kernel serial: this isolates Hessian
    # column parallelism from nested native-thread oversubscription.
    os.environ.setdefault("MATRIX_GFN2_NATIVE_THREADS", "1")
    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284),
         (-0.758602, 0.0, 0.504284)), dtype=float
    )
    measurements = []
    plan = build_sycart_hessian_plan(
        atoms,
        coordinates,
        basis_cartesian_from_sycart=water_symmetry_adapted_basis(coordinates),
        irreps=("A1", "A1", "B2"),
    )
    for workers in (1, 2, 4, 8):
        calculator = GFN2Calculator(atoms)
        started = time.perf_counter()
        result = sycart_numerical_hessian(calculator, plan, workers=workers)
        elapsed = time.perf_counter() - started
        measurements.append(
            {
                "workers": workers,
                "seconds": elapsed,
                "sycart_dimension": int(plan.basis.shape[1]),
                "rigid_coordinates_excluded": 6,
                "gradient_evaluations": result.gradient_evaluations,
                "hessian_symmetry_residual": float(
                    np.max(np.abs(result.hessian_hartree_per_coordinate2 - result.hessian_hartree_per_coordinate2.T))
                ),
            }
        )
        print(json.dumps(measurements[-1]), flush=True)
    output = Path(__file__).with_name("results") / "parallel_hessian_20260925.json"
    output.write_text(
        json.dumps(
            {
                "schema": "matrix.gfn2.parallel_sycart_hessian.v1",
                "protocol": "immutable TR-free SYCART finite difference of analytic gradients; inner native kernel serial",
                "atoms": atoms,
                "measurements": measurements,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
