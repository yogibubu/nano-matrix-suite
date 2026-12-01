#!/usr/bin/env python3
"""Independent large-system throughput test for MATRIX-GFN2 workers."""

from __future__ import annotations

import os
import json
from pathlib import Path
import resource
import time

import numpy as np

from matrix_gfn2 import GFN2Calculator
from large_system import methane_lattice


def main() -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    # 3,200 atoms exercises the large sparse/FMM route.  This run is focused
    # on the preferred four-worker configuration to bound the working set.
    atoms, coordinates = methane_lattice(640)

    print(f"system: {len(atoms)} atoms", flush=True)
    measurements = []
    for workers in (4,):
        started = time.perf_counter()
        calculator = GFN2Calculator(atoms, density_solver="sparse-sp2")
        calculator.evaluate_batch(
            np.repeat(coordinates[None, :, :], workers, axis=0),
            workers=workers,
            retain_electronic_state=False,
        )
        elapsed = time.perf_counter() - started
        per_calculation = elapsed / workers
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if os.uname().sysname != "Darwin":
            peak_rss *= 1024
        measurements.append({
            "threads": workers,
            "seconds": per_calculation,
            "peak_rss_bytes": peak_rss,
        })
        print(f"{workers:2d} threads  total={elapsed:.3f} s  per-calculation={per_calculation:.3f} s", flush=True)
    output = Path(__file__).with_name("results") / "large_thread_scaling.json"
    output.write_text(
        json.dumps({"atoms": len(atoms), "measurements": measurements}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
