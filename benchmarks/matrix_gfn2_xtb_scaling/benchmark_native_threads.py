#!/usr/bin/env python3
"""Benchmark controlled native parallelism for one large MATRIX-GFN2 job."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    script = (
        "import json,time; "
        "from matrix_gfn2 import GFN2Calculator; "
        "from large_system import methane_lattice; "
        "atoms,xyz=methane_lattice(320); "
        "calculator=GFN2Calculator(atoms,density_solver='sparse-sp2'); "
        "started=time.perf_counter(); result=calculator.evaluate(xyz); "
        "print(json.dumps({'seconds':time.perf_counter()-started,"
        "'energy_hartree':result.energy_hartree}))"
    )
    measurements = []
    for threads in (1, 2, 4):
        environment = os.environ.copy()
        environment["MATRIX_GFN2_NATIVE_THREADS"] = str(threads)
        environment["PYTHONPATH"] = os.pathsep.join(
            (
                str(root / "packages" / "matrix-gfn2" / "src"),
                str(Path(__file__).resolve().parent),
            )
        )
        completed = subprocess.run(
            (sys.executable, "-c", script),
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        measurement = json.loads(completed.stdout)
        measurement["threads"] = threads
        measurements.append(measurement)
        print(
            f"{threads} native threads: {measurement['seconds']:.3f} s",
            flush=True,
        )
    output = Path(__file__).with_name("results") / "native_thread_scaling.json"
    output.write_text(
        json.dumps({"atoms": 1600, "measurements": measurements}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
