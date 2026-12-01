#!/usr/bin/env python3
"""Benchmark portable rigid-body kernels on the active CPU architecture."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_mifune import RigidBodyState, native_mifune_build_info  # noqa: E402
from matrix_mifune.rigid import _body_forces_and_torques  # noqa: E402


def _median_time(callable_, repeats: int = 9) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        callable_()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def main() -> int:
    rng = np.random.default_rng(20260730)
    reference = np.asarray(
        ((0.0, 0.0, 0.0), (1.8, 0.0, 0.0), (-0.45, 1.74, 0.0))
    )
    geometries = [
        reference + rng.normal(size=3) + 0.01 * index
        for index in range(1100)
    ]
    masses = [np.asarray((16.0, 1.0, 1.0)) for _ in geometries]
    state = RigidBodyState.from_body_geometries(geometries, masses)
    gradient = rng.normal(size=(state.topology.atom_count, 3))

    timings = {}
    for backend in ("python", "compiled"):
        os.environ["MATRIX_NUMERICAL_BACKEND"] = backend
        timings[backend] = {
            "coordinates_seconds": _median_time(
                state.atomic_coordinates_bohr
            ),
            "force_torque_seconds": _median_time(
                lambda: _body_forces_and_torques(state, gradient)
            ),
        }
    report = {
        "schema": "matrix.mifune.native_rigid_benchmark.v1",
        "bodies": len(state.topology.body_coordinates_bohr),
        "atoms": state.topology.atom_count,
        "build": native_mifune_build_info(),
        "timings": timings,
        "speedup": {
            key: timings["python"][key] / timings["compiled"][key]
            for key in timings["python"]
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
