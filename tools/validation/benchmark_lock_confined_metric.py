#!/usr/bin/env python3
"""Benchmark and verify LOCK's full confined multidimensional kinetic action."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import time

import numpy as np

from matrix_rovib import LAMRotationSurface
from matrix_rovib.lam_rotation import _apply_lam_hamiltonian


def build_report(repeats: int) -> dict[str, object]:
    n = 17
    axes = (np.linspace(-2.0, 2.0, n), np.linspace(-1.5, 1.5, n))
    x, y = np.meshgrid(*axes, indexing="ij")
    shape = (n, n)
    metric = np.empty(shape + (2, 2))
    metric[..., 0, 0] = 650.0 + 20.0 * x * x
    metric[..., 1, 1] = 480.0 + 15.0 * y * y
    metric[..., 0, 1] = metric[..., 1, 0] = 35.0 * np.tanh(x * y)
    surface = LAMRotationSurface(
        coordinates=axes,
        potential_MHz=1200.0 * (x * x - 1.0) ** 2 + 500.0 * y * y,
        F_MHz=metric,
        rho=np.zeros(shape + (3, 2)),
        R_MHz=np.broadcast_to(np.diag((10000.0, 6000.0, 4000.0)), shape + (3, 3)),
        periodic=(False, False),
    )
    rng = np.random.default_rng(12)
    vectors = rng.normal(size=(n * n, 8)) + 1j * rng.normal(size=(n * n, 8))
    potential = surface.potential_MHz.reshape(-1)
    _apply_lam_hamiltonian(surface, vectors, potential=potential)
    started = time.perf_counter()
    for _ in range(repeats):
        _apply_lam_hamiltonian(surface, vectors, potential=potential)
    elapsed = time.perf_counter() - started
    identity = np.eye(n * n, dtype=complex)
    matrix = _apply_lam_hamiltonian(surface, identity, potential=potential)
    kinetic = matrix - np.diag(potential)
    hermiticity = float(np.max(np.abs(matrix - matrix.conj().T)))
    minimum = float(np.min(np.linalg.eigvalsh(kinetic)))
    checks = {"hermitian": hermiticity < 1.0e-8, "positive_semidefinite": minimum > -1.0e-7}
    return {
        "schema": "matrix.lock.confined_metric_benchmark.v1",
        "host": {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version()},
        "problem": {"grid_shape": list(shape), "vectors_per_action": vectors.shape[1], "repeats": repeats},
        "timing": {"elapsed_seconds": elapsed, "actions_per_second": repeats / elapsed},
        "numerics": {"hermiticity_error_MHz": hermiticity, "minimum_kinetic_eigenvalue_MHz": minimum},
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report(args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
