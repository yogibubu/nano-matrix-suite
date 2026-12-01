#!/usr/bin/env python3
"""Benchmark analytic and preindexed multi-type ZAFF Exp-PE evaluation."""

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

from matrix_zaff import ExpPELookupPlan, evaluate_damped_exppe_dimensionless  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, default=200)
    parser.add_argument("--candidate-atoms", type=int, default=50)
    parser.add_argument("--environment-atoms", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rng = np.random.default_rng(20260731)
    shape = (args.candidates, args.candidate_atoms, args.environment_atoms)
    distances = rng.uniform(0.7, 3.5, size=shape)
    alpha = np.resize(
        np.asarray((8.0, 10.0, 12.0, 14.0, 16.0)),
        shape[1:],
    )
    plan = ExpPELookupPlan.compile(alpha)

    def measure(function):
        function()
        samples = []
        value = None
        for _ in range(args.repeats):
            started = time.perf_counter()
            value = function()
            samples.append(time.perf_counter() - started)
        return min(samples), value

    analytic_time, analytic = measure(
        lambda: evaluate_damped_exppe_dimensionless(
            distances, alpha, radial_evaluation="analytic"
        )
    )
    lookup_time, lookup = measure(lambda: plan.evaluate_squared(distances**2))
    difference = np.abs(lookup - analytic)
    report = {
        "schema": "matrix.zaff.exppe_lookup_benchmark.v1",
        "shape": list(shape),
        "alpha_keys": list(plan.alpha_keys),
        "analytic_seconds": analytic_time,
        "preindexed_lookup_seconds": lookup_time,
        "speedup": analytic_time / lookup_time,
        "maximum_absolute_dimensionless_error": float(np.max(difference)),
        "rms_dimensionless_error": float(np.sqrt(np.mean(difference**2))),
    }
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
