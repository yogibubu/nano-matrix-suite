#!/usr/bin/env python3
"""Reproducible ORACLE geometry/topology and orbital-region scaling probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time

import numpy as np
from threadpoolctl import threadpool_limits

from matrix_oracle import perceive_orbital_regions


def read_xyz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    natoms = int(lines[0])
    records = [line.split() for line in lines[2 : 2 + natoms]]
    if len(records) != natoms:
        raise ValueError(f"incomplete XYZ file: {path}")
    numbers = np.asarray(
        [{"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17,
          "Br": 35, "I": 53}[record[0]] for record in records],
        dtype=int,
    )
    coordinates = np.asarray(
        [[float(value) for value in record[1:4]] for record in records],
        dtype=float,
    )
    return coordinates, numbers


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("structures", nargs="+", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("oracle_regions.json"))
    options = parser.parse_args()
    if options.repeats < 3:
        parser.error("at least three repetitions are required")

    records = []
    for structure in options.structures:
        coordinates, numbers = read_xyz(structure)
        samples = []
        plan = None
        with threadpool_limits(limits=1):
            for _ in range(options.repeats):
                started = time.perf_counter()
                plan = perceive_orbital_regions(coordinates, numbers)
                samples.append(time.perf_counter() - started)
        assert plan is not None
        median = statistics.median(samples)
        records.append(
            {
                "structure": f"{structure.parent.name}/{structure.name}",
                "cohort": (
                    "nested-md-snapshot"
                    if structure.parent.name == "nested_md_clusters"
                    else "fcc-reference-bath"
                ),
                "sha256": hashlib.sha256(structure.read_bytes()).hexdigest(),
                "atoms": len(numbers),
                "seconds": samples,
                "median_seconds": median,
                "topology_backend": plan.topology_backend,
                "candidate_pairs": plan.topology_candidate_pairs,
                "bonds": len(plan.bonds),
                "regions": len(plan.regions),
            }
        )
        print(
            f"{len(numbers):7d} atoms {median:10.6f} s "
            f"{plan.topology_backend:24s} "
            f"pairs={plan.topology_candidate_pairs:8d} "
            f"bonds={len(plan.bonds):7d} regions={len(plan.regions):7d}",
            flush=True,
        )

    for cohort in {record["cohort"] for record in records}:
        selected = [record for record in records if record["cohort"] == cohort]
        for previous, current in zip(selected, selected[1:]):
            size_ratio = current["atoms"] / previous["atoms"]
            time_ratio = current["median_seconds"] / previous["median_seconds"]
            current["exponent_from_previous"] = (
                float(np.log(time_ratio) / np.log(size_ratio))
                if size_ratio > 1 and time_ratio > 0
                else None
            )

    output = options.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema": "oracle.orbital_region_scaling.v1",
                "protocol": "resident ORACLE geometry/topology and region perception; median wall time",
                "repeats": options.repeats,
                "threads": 1,
                "host": platform.node(),
                "platform": platform.platform(),
                "thread_environment": {
                    key: os.environ.get(key)
                    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
                },
                "records": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
