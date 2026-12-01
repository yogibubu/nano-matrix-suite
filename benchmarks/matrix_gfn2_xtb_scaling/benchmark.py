#!/usr/bin/env python3
"""Reproducible resident MATRIX-GFN2 versus native-xTB timing campaign."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor


CASES = (
    ("methane", "benchmarks/matrix_gfn2_xtb_scaling/geometries/c1.xyz"),
    ("ethane", "benchmarks/matrix_gfn2_xtb_scaling/geometries/c2.xyz"),
    ("n-butane", "benchmarks/matrix_gfn2_xtb_scaling/geometries/c4.xyz"),
    ("n-hexane", "benchmarks/matrix_gfn2_xtb_scaling/geometries/c6.xyz"),
    ("n-octane", "benchmarks/matrix_gfn2_xtb_scaling/geometries/c8.xyz"),
    ("n-decane", "benchmarks/matrix_gfn2_xtb_scaling/geometries/c10.xyz"),
    ("n-dodecane", "benchmarks/matrix_gfn2_xtb_scaling/geometries/c12.xyz"),
)


def read_xyz(path: Path):
    import numpy as np

    lines = path.read_text(encoding="utf-8").splitlines()
    natoms = int(lines[0])
    records = [line.split() for line in lines[2 : 2 + natoms]]
    if len(records) != natoms:
        raise ValueError(f"incomplete XYZ file: {path}")
    atoms = tuple(record[0] for record in records)
    coordinates = np.asarray(
        [[float(value) for value in record[1:4]] for record in records]
    )
    return atoms, coordinates


def matrix_sample(atoms, coordinates):
    from matrix_gfn2 import GFN2Calculator

    # Constructor setup is retained by LINK.  A fresh calculator per sample
    # deliberately disables density restart while timing the full resident
    # energy+analytic-gradient evaluation.
    calculator = GFN2Calculator(atoms)
    started = time.perf_counter_ns()
    result = calculator.evaluate(coordinates)
    elapsed = (time.perf_counter_ns() - started) * 1.0e-9
    return elapsed, result.iterations, calculator._basis_template.norbitals


def xtb_sample(executable: str, xyz: Path, environment: dict[str, str]) -> float:
    with tempfile.TemporaryDirectory(prefix="matrix-xtb-timing-") as directory:
        target = Path(directory) / "input.xyz"
        shutil.copy2(xyz, target)
        started = time.perf_counter_ns()
        process = subprocess.run(
            (executable, str(target), "--gfn", "2", "--grad", "--parallel", "1"),
            cwd=directory,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        elapsed = (time.perf_counter_ns() - started) * 1.0e-9
        if process.returncode:
            raise RuntimeError(process.stderr.decode(errors="replace")[-2000:])
        return elapsed


def matrix_thread_sample(atoms, coordinates, workers: int) -> float:
    """Throughput of independent resident calculations at a fixed thread count."""
    def run_one(_index: int) -> None:
        matrix_sample(atoms, coordinates)

    started = time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tuple(executor.map(run_one, range(workers)))
    return (time.perf_counter_ns() - started) * 1.0e-9 / workers


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--xtb", default=shutil.which("xtb"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    options = parser.parse_args()
    if options.repeats < 3:
        parser.error("at least three timed repetitions are required")
    if not options.xtb:
        parser.error("native xtb executable was not found")

    for variable in (
        "OMP_NUM_THREADS",
        "OMP_MAX_ACTIVE_LEVELS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "1"
    environment = os.environ.copy()
    root = Path(__file__).resolve().parents[2]
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    version = subprocess.run(
        (options.xtb, "--version"), capture_output=True, text=True, check=True
    ).stdout
    records = []
    for name, relative in CASES:
        xyz = root / relative
        atoms, coordinates = read_xyz(xyz)
        cold_seconds, _, _ = matrix_sample(atoms, coordinates)
        matrix_sample(atoms, coordinates)  # warm shared libraries and native kernels
        xtb_sample(options.xtb, xyz, environment)
        matrix_times = []
        xtb_times = []
        iterations = []
        orbitals = 0
        for _ in range(options.repeats):
            elapsed, count, orbitals = matrix_sample(atoms, coordinates)
            matrix_times.append(elapsed)
            iterations.append(count)
            xtb_times.append(xtb_sample(options.xtb, xyz, environment))
        records.append(
            {
                "system": name,
                "xyz": relative,
                "atoms": len(atoms),
                "orbitals": orbitals,
                "matrix_seconds": matrix_times,
                "matrix_cold_seconds": cold_seconds,
                "xtb_seconds": xtb_times,
                "matrix_iterations": iterations,
                "matrix_median_seconds": statistics.median(matrix_times),
                "xtb_median_seconds": statistics.median(xtb_times),
            }
        )
        print(
            f"{name:12s} {len(atoms):3d} atoms  "
            f"MATRIX warm {statistics.median(matrix_times):.6f} s  "
            f"cold {cold_seconds:.6f} s  "
            f"xTB {statistics.median(xtb_times):.6f} s",
            flush=True,
        )
    thread_atoms, thread_coordinates = read_xyz(
        root / "benchmarks/matrix_gfn2_xtb_scaling/geometries/c12.xyz"
    )
    thread_scaling = []
    for workers in (1, 2, 4, 8):
        per_calculation = matrix_thread_sample(
            thread_atoms, thread_coordinates, workers
        )
        thread_scaling.append({"threads": workers, "matrix_seconds": per_calculation})
        print(
            f"thread benchmark  {workers} threads  "
            f"MATRIX {per_calculation:.6f} s/calc",
            flush=True,
        )

    metadata = {
        "protocol": "energy+analytic gradient; one thread; warm libraries; median wall time",
        "matrix_scope": "resident evaluation, constructor excluded, fresh density per sample",
        "matrix_cold_scope": "first resident evaluation for each fresh calculator after module import; constructor excluded",
        "xtb_scope": "native xtb executable end-to-end invocation",
        "repeats": options.repeats,
        "host": os.uname().nodename,
        "xtb_executable": str(Path(options.xtb).resolve()),
        "xtb_version_banner": version.strip(),
        "records": records,
        "thread_scaling": thread_scaling,
    }
    (output / "timings.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            lineterminator="\n",
            fieldnames=(
                "system",
                "atoms",
                "orbitals",
                "matrix_median_seconds",
                "matrix_cold_seconds",
                "xtb_median_seconds",
                "matrix_iterations",
            ),
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    key: (
                        ";".join(str(value) for value in record[key])
                        if key == "matrix_iterations"
                        else record[key]
                    )
                    for key in writer.fieldnames
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
