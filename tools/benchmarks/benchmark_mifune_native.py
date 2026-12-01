#!/usr/bin/env python3
"""Benchmark portable MIFUNE rigid-body and adaptive-shell kernels."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from typing import Callable

import numpy as np

from matrix_mifune import (
    AdaptiveSolventShells,
    RigidBodyState,
    native_mifune_build_info,
)
from matrix_mifune.rigid import _body_forces_and_torques


def _timing(function: Callable[[], object], repeats: int) -> float:
    function()
    samples = []
    for _ in range(int(repeats)):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return float(statistics.median(samples))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bodies", type=int, default=1000)
    parser.add_argument("--solute-sites", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=31)
    args = parser.parse_args()
    if args.bodies < 1 or args.solute_sites < 1 or args.repeats < 3:
        parser.error("benchmark sizes and repeats must be positive")

    rng = np.random.default_rng(20260730)
    reference = np.asarray(
        ((-0.8, 0.1, 0.0), (0.3, -0.7, 0.2), (0.5, 0.6, -0.2))
    )
    geometries = [
        reference + rng.normal(size=3) + index * 0.001
        for index in range(args.bodies)
    ]
    masses = [np.asarray((16.0, 1.0, 1.0)) for _ in geometries]
    os.environ["MATRIX_NUMERICAL_BACKEND"] = "python"
    state = RigidBodyState.from_body_geometries(geometries, masses)
    gradient = rng.normal(size=(state.topology.atom_count, 3))
    centers = rng.normal(size=(args.bodies, 3))
    sites = rng.normal(size=(args.solute_sites, 3))
    operations = {
        "rigid_atomic_coordinates": state.atomic_coordinates_bohr,
        "rigid_force_torque_reduction": lambda: _body_forces_and_torques(
            state,
            gradient,
        ),
        "minimum_site_distance": lambda: (
            AdaptiveSolventShells._minimum_site_distance(centers, sites)
        ),
    }
    results: dict[str, object] = {
        "schema": "matrix.mifune.native_benchmark.v1",
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "bodies": args.bodies,
        "atoms": state.topology.atom_count,
        "solute_sites": args.solute_sites,
        "native_build": native_mifune_build_info(),
        "operations": {},
    }
    for name, operation in operations.items():
        timings = {}
        references = {}
        for backend in ("python", "compiled"):
            os.environ["MATRIX_NUMERICAL_BACKEND"] = backend
            references[backend] = operation()
            timings[backend] = _timing(operation, args.repeats)
        if isinstance(references["python"], tuple):
            for expected, actual in zip(
                references["python"],
                references["compiled"],
                strict=True,
            ):
                np.testing.assert_allclose(actual, expected, atol=3.0e-15, rtol=3.0e-15)
        else:
            np.testing.assert_allclose(
                references["compiled"],
                references["python"],
                atol=3.0e-15,
                rtol=3.0e-15,
            )
        results["operations"][name] = {
            "python_milliseconds": 1000.0 * timings["python"],
            "compiled_milliseconds": 1000.0 * timings["compiled"],
            "speedup": timings["python"] / timings["compiled"],
        }
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
