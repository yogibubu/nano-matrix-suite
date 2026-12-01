"""Reproducible SERAPH construction microbenchmark.

The script reports warm compiled-CPU throughput and the selected accelerator
metadata.  It is diagnostic rather than a pass/fail scientific benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_seraph import SeraphBuilder, SeraphRequest, SolventTemplate  # noqa: E402


def _request(count: int, candidates: int, backend: str, workers: int) -> SeraphRequest:
    solvent = SolventTemplate(
        name="water",
        elements=("O", "H", "H"),
        coordinates_angstrom=np.asarray(
            ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239987, 0.926627, 0.0))
        ),
        charges_e=np.asarray((-0.834, 0.417, 0.417)),
    )
    return SeraphRequest(
        solute_elements=("O", "H", "H"),
        solute_coordinates_angstrom=solvent.coordinates_angstrom,
        solute_charges_e=np.asarray((-0.8, 0.4, 0.4)),
        solvent=solvent,
        target_count=int(count),
        candidates_per_step=int(candidates),
        compute_backend=str(backend),
        workers=int(workers),
        seed=61453,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark SERAPH candidate scoring")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--candidates", type=int, default=192)
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu", "mps", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    request = _request(args.count, args.candidates, args.backend, args.workers)
    SeraphBuilder(
        _request(1, max(8, min(args.candidates, 32)), "cpu", args.workers)
    ).build()
    started = time.perf_counter()
    build = SeraphBuilder(request).build()
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "schema": "matrix.seraph.benchmark.v1",
                "molecule_count": build.molecule_count,
                "candidates_per_step": args.candidates,
                "candidate_evaluations": sum(step.candidate_count for step in build.steps),
                "elapsed_seconds": elapsed,
                "molecules_per_second": build.molecule_count / elapsed,
                "candidate_evaluations_per_second": (
                    sum(step.candidate_count for step in build.steps) / elapsed
                ),
                "execution": build.handoff["execution"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
