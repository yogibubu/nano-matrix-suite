#!/usr/bin/env python3
"""Benchmark the audited MIFUNE GPU electrostatic surrogate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_mifune import (  # noqa: E402
    TorchPairwiseElectrostaticSurrogate,
    gpu_acceleration_info,
)


def _reference(
    coordinates: np.ndarray,
    charges: np.ndarray,
    groups: np.ndarray,
) -> tuple[float, np.ndarray]:
    displacement = coordinates[:, None, :] - coordinates[None, :, :]
    distance2 = np.sum(displacement**2, axis=2)
    active = np.triu(groups[:, None] != groups[None, :], k=1)
    safe = np.where(active, distance2, 1.0)
    pair = np.where(
        active,
        charges[:, None] * charges[None, :] / np.sqrt(safe),
        0.0,
    )
    pair_gradient = -pair[:, :, None] * displacement / safe[:, :, None]
    gradient = np.sum(pair_gradient, axis=1) - np.sum(pair_gradient, axis=0)
    return float(np.sum(pair)), gradient


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", type=int, default=1200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=20260730)
    args = parser.parse_args()
    if args.sites < 16 or args.repeats < 1:
        parser.error("benchmark size and repeats must be positive")
    rng = np.random.default_rng(args.seed)
    coordinates = rng.normal(size=(args.sites, 3))
    charges = rng.normal(size=args.sites)
    groups = np.arange(args.sites, dtype=int)
    surrogate = TorchPairwiseElectrostaticSurrogate(
        charges,
        groups,
        device=args.device,
    )
    surrogate.energy_gradient(coordinates)
    gpu_times = []
    gpu_result = None
    for repeat in range(args.repeats):
        shifted = coordinates.copy()
        shifted[0, 0] += 1.0e-5 * repeat
        start = time.perf_counter()
        gpu_result = surrogate.energy_gradient(shifted)
        gpu_times.append(time.perf_counter() - start)
    reference_start = time.perf_counter()
    reference_energy, reference_gradient = _reference(
        shifted,
        charges,
        groups,
    )
    reference_seconds = time.perf_counter() - reference_start
    assert gpu_result is not None
    report = {
        "schema": "matrix.mifune.gpu_benchmark.v1",
        "device": surrogate.device,
        "sites": args.sites,
        "gpu_acceleration": gpu_acceleration_info(),
        "median_surrogate_seconds": float(np.median(gpu_times)),
        "numpy_reference_seconds": reference_seconds,
        "speedup_over_numpy_reference": (
            reference_seconds / float(np.median(gpu_times))
        ),
        "float32_energy_absolute_error_hartree": abs(
            gpu_result.energy_hartree - reference_energy
        ),
        "float32_gradient_maximum_absolute_error_hartree_per_bohr": float(
            np.max(
                np.abs(
                    gpu_result.gradient_hartree_per_bohr
                    - reference_gradient
                )
            )
        ),
        "correction_policy": (
            "mandatory float64 ExactMinusSurrogate on a slower r-RESPA clock"
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
