#!/usr/bin/env python3
"""Run the fixed-geometry ORACLE H-bond population matrix in parallel."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))


def _tasks() -> list[dict[str, object]]:
    from matrix_oracle import (
        build_hbond_training_geometry,
        standard_hbond_training_complexes,
        standard_hbond_training_molecules,
    )

    tasks: list[dict[str, object]] = []
    for name, molecule in standard_hbond_training_molecules().items():
        tasks.append(
            {
                "identifier": f"monomer__{name}",
                "atoms": molecule.atoms,
                "coordinates": molecule.coordinates_angstrom.tolist(),
            }
        )
    for specification in standard_hbond_training_complexes():
        geometry = build_hbond_training_geometry(specification)
        tasks.append(
            {
                "identifier": f"dimer__{specification.identifier}",
                "atoms": geometry.atoms,
                "coordinates": geometry.coordinates_angstrom.tolist(),
            }
        )
    return tasks


def _calculate(
    task: dict[str, object],
    *,
    cache_directory: str,
    threads: int,
    accuracy_level: str,
    basis: str | None,
) -> dict[str, object]:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    from matrix_oracle import (
        OracleElectronicPopulationWorkflow,
        PySCFOraclePopulationBackend,
    )

    workflow = OracleElectronicPopulationWorkflow(
        PySCFOraclePopulationBackend(threads=threads),
        cache_directory=cache_directory,
    )
    calculation = workflow.calculate(
        str(task["identifier"]),
        tuple(str(atom) for atom in task["atoms"]),
        task["coordinates"],
        accuracy_level=accuracy_level,
        basis=basis,
    )
    return {
        "identifier": calculation.identifier,
        "cache_key": calculation.cache_key,
        "energy_hartree": calculation.energy_hartree,
        "converged": calculation.converged,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--accuracy-level", default="L0")
    parser.add_argument("--basis")
    args = parser.parse_args()
    if args.workers < 1 or args.threads_per_worker < 1:
        parser.error("workers and threads-per-worker must be positive")

    run_dir = args.run_dir.expanduser().resolve()
    cache = run_dir / "population-cache"
    run_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    tasks = _tasks()
    manifest = {
        "schema": "matrix.oracle.hbond_training_run.v1",
        "accuracy_level": str(args.accuracy_level).upper(),
        "basis": args.basis,
        "workers": args.workers,
        "threads_per_worker": args.threads_per_worker,
        "task_count": len(tasks),
        "status": "RUNNING",
        "started_unix": time.time(),
        "tasks": [task["identifier"] for task in tasks],
    }
    manifest_path = run_dir / "run.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    completed: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_to_task = {
            executor.submit(
                _calculate,
                task,
                cache_directory=str(cache),
                threads=args.threads_per_worker,
                accuracy_level=str(args.accuracy_level).upper(),
                basis=args.basis,
            ): task
            for task in tasks
        }
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                record = future.result()
                completed.append(record)
                print(
                    f"[{len(completed) + len(failures):02d}/{len(tasks):02d}] "
                    f"PASS {record['identifier']}",
                    flush=True,
                )
            except Exception as exc:
                failure = {
                    "identifier": str(task["identifier"]),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                failures.append(failure)
                print(
                    f"[{len(completed) + len(failures):02d}/{len(tasks):02d}] "
                    f"FAIL {failure['identifier']}: {failure['error']}",
                    flush=True,
                )

    manifest.update(
        {
            "status": "FAILED" if failures else "COMPLETED",
            "finished_unix": time.time(),
            "completed": sorted(completed, key=lambda item: str(item["identifier"])),
            "failures": failures,
        }
    )
    if not failures:
        from matrix_oracle import (
            OracleElectronicPopulationWorkflow,
            PySCFOraclePopulationBackend,
            run_standard_hbond_training,
            write_hbond_training_result,
        )

        workflow = OracleElectronicPopulationWorkflow(
            PySCFOraclePopulationBackend(threads=args.threads_per_worker),
            cache_directory=cache,
        )
        result = run_standard_hbond_training(
            workflow,
            accuracy_level=str(args.accuracy_level).upper(),
            basis=args.basis,
        )
        output = write_hbond_training_result(
            result,
            run_dir / "hbond_charge_response_l0.json",
        )
        manifest["result"] = str(output)
        print(f"WROTE {output}", flush=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
