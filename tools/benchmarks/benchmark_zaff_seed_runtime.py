#!/usr/bin/env python3
"""Benchmark the three derivative tiers of the transferable ZAFF runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_architect import compile_zaff_seed_model  # noqa: E402
from matrix_zaff.seed_runtime import (  # noqa: E402
    ZaffSeedDynamicsRuntime,
    evaluate_zaff_seed_energy,
)


def water_box(count: int) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    columns = int(np.ceil(count ** (1.0 / 3.0)))
    centers = []
    for index in range(count):
        x = index % columns
        y = (index // columns) % columns
        z = index // (columns * columns)
        centers.append((3.6 * x, 3.6 * y, 3.6 * z))
    reference = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.2390, 0.9270, 0.0))
    )
    coordinates = (
        np.asarray(centers)[:, None, :] + reference[None, :, :]
    ).reshape(-1, 3)
    atoms = tuple(("O", "H", "H") * count)
    charges = np.tile(np.asarray((-0.84844, 0.42422, 0.42422)), count)
    return atoms, coordinates, charges


def timed(callback, repeats: int) -> float:
    callback()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        callback()
        samples.append(time.perf_counter() - start)
    return float(statistics.median(samples))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waters", type=int, nargs="+", default=(8, 16, 32))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows = []
    for water_count in args.waters:
        atoms, coordinates, charges = water_box(water_count)
        model = compile_zaff_seed_model(atoms, coordinates, charges)
        runtime = ZaffSeedDynamicsRuntime(model)
        rng = np.random.default_rng(20260726 + water_count)
        trial = coordinates + rng.normal(0.0, 0.01, size=coordinates.shape)
        direction = np.linspace(-0.01, 0.01, coordinates.size)

        energy_seconds = timed(
            lambda: evaluate_zaff_seed_energy(
                model,
                trial,
                neighbor_list=runtime.neighbor_list,
                electrostatic_operator=runtime.electrostatics,
                charge_response_runtime=runtime.charge_response,
                runtime_policy=runtime.policy,
                morse_bond_arrays=runtime.morse_bond_arrays,
            ),
            args.repeats,
        )
        gradient_seconds = timed(
            lambda: runtime.evaluate(trial),
            args.repeats,
        )
        hessian_vector_seconds = timed(
            lambda: runtime.hessian_vector_product(trial, direction),
            args.repeats,
        )
        rows.append(
            {
                "waters": water_count,
                "atoms": len(atoms),
                "bonds": len(model["bonds"]),
                "angles": len(model["angles"]),
                "torsions": len(model["torsions"]),
                "seconds": {
                    "energy": energy_seconds,
                    "energy_gradient": gradient_seconds,
                    "hessian_vector": hessian_vector_seconds,
                },
            }
        )
    print(
        json.dumps(
            {
                "schema": "matrix.zaff.seed-runtime-benchmark.v1",
                "platform": platform.platform(),
                "python": platform.python_version(),
                "repeats": args.repeats,
                "rows": rows,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
