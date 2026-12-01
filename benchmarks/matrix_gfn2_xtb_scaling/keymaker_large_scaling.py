#!/usr/bin/env python3
"""KEYMAKER-authorized recurrent sparse MATRIX-GFN2 scaling campaign."""

from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
from time import perf_counter_ns


from large_system import methane_lattice


def main(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    options = request["options"]
    sizes = tuple(int(value) for value in options["sizes"])
    if os.environ.get("MATRIX_AUTHORIZED_THREADS_PER_PROCESS") != "1":
        raise RuntimeError("large scaling benchmark requires one authorized thread")
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(
        ("git", "rev-parse", "HEAD"), cwd=root, text=True
    ).strip()
    if commit != str(options["expected_commit"]):
        raise RuntimeError(f"code snapshot changed: expected {options['expected_commit']}, found {commit}")
    from matrix_gfn2 import GFN2Calculator

    records = []
    for natoms in sizes:
        if natoms % 5:
            raise ValueError("methane lattice sizes must be multiples of five")
        atoms, coordinates = methane_lattice(natoms // 5)
        calculator = GFN2Calculator(atoms, density_solver="sparse-sp2")
        calculator.evaluate(coordinates, compute_cm5=False, compute_bond_orders=False)
        repeats = 3 if natoms <= 1600 else 1
        timings = []
        result = None
        for sample in range(repeats):
            point = coordinates.copy()
            point[sample % natoms, sample % 3] += (sample + 1) * 1.0e-6
            started = perf_counter_ns()
            result = calculator.evaluate(
                point, compute_cm5=False, compute_bond_orders=False
            )
            timings.append((perf_counter_ns() - started) * 1.0e-9)
        assert result is not None
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform != "darwin":
            peak_rss *= 1024
        records.append(
            {
                "atoms": natoms,
                "orbitals": calculator._basis_template.norbitals,
                "median_seconds": statistics.median(timings),
                "samples_seconds": timings,
                "iterations": int(result.iterations),
                "density_solver": result.density_solver,
                "routing": calculator._last_sparse_routing,
                "peak_rss_bytes": peak_rss,
            }
        )
    payload = {
        "schema": "matrix.keymaker.gfn2_recurrent_sparse_scaling.v1",
        "status": "complete",
        "protocol": {
            "system": "separated methane lattice",
            "property": "energy+analytic-gradient",
            "solver": "sparse-sp2",
            "resident_restart": True,
            "warmup_timed": False,
            "threads": 1,
            "repeats": "3 through 1600 atoms; 1 above",
            "cm5": False,
            "bond_orders": False,
        },
        "software": {"matrix_commit": commit},
        "records": records,
    }
    target = Path(request["expected_result"]).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: keymaker_large_scaling.py REQUEST.json")
    raise SystemExit(main(Path(sys.argv[1]).expanduser().resolve()))
