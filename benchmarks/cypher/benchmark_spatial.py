#!/usr/bin/env python3
"""Synthetic scaling check for CYPHER spatial analysis without scientific data."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_cypher import hydrogen_bonds  # noqa: E402


def _frames(frame_count: int, molecule_count: int) -> np.ndarray:
    rng = np.random.default_rng(90210)
    oxygen = rng.uniform(-20.0, 20.0, size=(frame_count, molecule_count, 3))
    frames = np.empty((frame_count, molecule_count, 3, 3))
    frames[:, :, 0] = oxygen
    frames[:, :, 1] = oxygen + np.asarray((0.9572, 0.0, 0.0))
    frames[:, :, 2] = oxygen + np.asarray((-0.2399872, 0.927297, 0.0))
    return frames


def _brute(frame: np.ndarray) -> int:
    total = 0
    cosine_limit = math.cos(math.radians(135.0))
    for donor in range(len(frame)):
        for hydrogen_site in (1, 2):
            hydrogen = frame[donor, hydrogen_site]
            donor_vector = frame[donor, 0] - hydrogen
            displacement = frame[:, 0] - hydrogen
            distance = np.linalg.norm(displacement, axis=1)
            cosine = displacement @ donor_vector / (
                np.maximum(distance, 1.0e-12) * np.linalg.norm(donor_vector)
            )
            mask = np.arange(len(frame)) != donor
            total += int(
                np.count_nonzero(
                    mask & (distance <= 2.5) & (cosine <= cosine_limit)
                )
            )
    return total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--molecules", type=int, default=1000)
    args = parser.parse_args()
    frames = _frames(args.frames, args.molecules)

    start = time.perf_counter()
    reference = [_brute(frame) for frame in frames]
    brute_seconds = time.perf_counter() - start
    start = time.perf_counter()
    fast = [hydrogen_bonds(frame)[0] for frame in frames]
    cypher_seconds = time.perf_counter() - start
    if reference != fast:
        raise RuntimeError("CYPHER and brute-force results differ")
    print(f"frames={args.frames} molecules={args.molecules}")
    print(f"brute_seconds={brute_seconds:.6f}")
    print(f"cypher_seconds={cypher_seconds:.6f}")
    print(f"speedup={brute_seconds / cypher_seconds:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
