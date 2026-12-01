#!/usr/bin/env python3
"""Benchmark local electrostatic proposals and accepted dynamic-FMM updates."""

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

from matrix_zaff.dynamic_nonbonded import DynamicMolecularFMM  # noqa: E402


def waters(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    side = 38.0 * (count / 512.0) ** (1.0 / 3.0)
    centers = rng.uniform(-0.5 * side, 0.5 * side, size=(count, 3))
    reference = np.asarray(
        ((0.0, 0.0, 0.0), (0.757, 0.586, 0.0), (-0.757, 0.586, 0.0))
    )
    return centers[:, None, :] + reference, np.asarray((-0.84844, 0.42422, 0.42422))


def median_seconds(callback, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        callback()
        samples.append(time.perf_counter() - start)
    return float(statistics.median(samples))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecules", type=int, nargs="+", default=(256, 512, 1024))
    parser.add_argument("--proposals", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260726)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    for count in args.molecules:
        coordinates, charges = waters(count, args.seed + count)
        engine = DynamicMolecularFMM(
            coordinates,
            charges,
            expansion_order=4,
            opening_angle=0.18,
            leaf_size=12,
        )
        groups = rng.integers(0, count, size=args.proposals)
        displacements = rng.normal(
            0.0, 0.04, size=(args.proposals, coordinates.shape[1], 3)
        )

        def proposals() -> None:
            for index, group in enumerate(groups):
                reference = coordinates[group]
                engine.interaction_energy_difference(
                    reference + displacements[index],
                    reference,
                    int(group),
                )

        proposals()
        proposal_seconds = median_seconds(proposals, args.repeats)

        update_groups = groups[: min(32, len(groups))]
        update_displacements = displacements[: len(update_groups)] * 0.05

        def updates() -> None:
            for index, group in enumerate(update_groups):
                geometry = engine.coordinates[group] + update_displacements[index]
                engine.update_group(int(group), geometry)

        update_seconds = median_seconds(updates, args.repeats)
        rows.append(
            {
                "molecules": count,
                "sites": int(count * len(charges)),
                "microseconds_per_proposal": (
                    1.0e6 * proposal_seconds / args.proposals
                ),
                "microseconds_per_accepted_update": (
                    1.0e6 * update_seconds / len(update_groups)
                ),
                "tree_nodes": len(engine.nodes),
                "tree_rebuilds": engine.rebuild_count,
                "local_updates": engine.local_update_count,
            }
        )
    print(
        json.dumps(
            {
                "schema": "matrix.zaff.dynamic-fmm-benchmark.v1",
                "platform": platform.platform(),
                "python": platform.python_version(),
                "proposals_per_sample": args.proposals,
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
