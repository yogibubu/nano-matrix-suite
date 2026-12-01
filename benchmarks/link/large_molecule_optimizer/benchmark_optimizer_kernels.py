#!/usr/bin/env python3
"""Measure the dense LINK minimum-step working set without electronic calls.

Each size runs in a fresh subprocess so ``ru_maxrss`` remains attributable to
that coordinate dimension.  Timings are report-only and are never used as
portable pass/fail thresholds.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np


SCHEMA = "matrix.link.large_molecule_optimizer_profile.v1"


def _timed(records: dict[str, float], name: str, operation):
    started = perf_counter()
    value = operation()
    records[name] = perf_counter() - started
    return value


def _run_child(ncoord: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(int(seed))
    source = rng.standard_normal((ncoord, ncoord))
    hessian = source @ source.T / max(ncoord, 1) + np.eye(ncoord) * 0.1
    metric = np.diag(np.linspace(0.5, 2.0, ncoord))
    gradient = rng.standard_normal(ncoord)
    records: dict[str, float] = {}

    metric_values, metric_vectors = _timed(
        records, "metric_eigh_seconds", lambda: np.linalg.eigh(metric)
    )
    inverse_sqrt_metric = _timed(
        records,
        "metric_inverse_sqrt_seconds",
        lambda: metric_vectors
        @ np.diag(1.0 / np.sqrt(metric_values))
        @ metric_vectors.T,
    )
    orthonormal = _timed(
        records,
        "orthonormal_congruence_seconds",
        lambda: inverse_sqrt_metric @ hessian @ inverse_sqrt_metric,
    )
    hessian_values, hessian_vectors = _timed(
        records, "hessian_eigh_seconds", lambda: np.linalg.eigh(orthonormal)
    )
    effective = _timed(
        records,
        "hessian_recompose_seconds",
        lambda: hessian_vectors
        @ np.diag(np.maximum(hessian_values, 1.0e-4))
        @ hessian_vectors.T,
    )
    _timed(
        records,
        "dense_solve_seconds",
        lambda: np.linalg.solve(effective, inverse_sqrt_metric @ gradient),
    )
    dense_bytes = int(hessian.nbytes)
    raw_peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_bytes = raw_peak_rss if sys.platform == "darwin" else raw_peak_rss * 1024
    return {
        "active_coordinates": int(ncoord),
        "one_dense_square_matrix_bytes": dense_bytes,
        "hessian_plus_metric_bytes": 2 * dense_bytes,
        "component_seconds": records,
        "component_seconds_total": float(sum(records.values())),
        "peak_rss_bytes": peak_rss_bytes,
    }


def _profile_parent(sizes: tuple[int, ...], seed: int) -> dict[str, object]:
    records = []
    for index, size in enumerate(sizes):
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child-size",
                str(size),
                "--seed",
                str(seed + index),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        records.append(json.loads(completed.stdout))
    root = Path(__file__).resolve().parents[3]
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "schema": SCHEMA,
        "timing_policy": "report_only_no_cross_host_wall_thresholds",
        "profile_scope": (
            "dense minimum-step metric whitening, Hessian conditioning, and solve; "
            "electronic evaluation and SONIC construction excluded"
        ),
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "logical_cpu_count": os.cpu_count(),
        },
        "git_commit": commit,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=(96, 192, 384, 768, 1536, 3072))
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--child-size", type=int, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.child_size is not None:
        print(json.dumps(_run_child(arguments.child_size, arguments.seed), sort_keys=True))
        return 0
    if any(size <= 0 for size in arguments.sizes):
        raise SystemExit("all coordinate sizes must be positive")
    payload = _profile_parent(tuple(arguments.sizes), arguments.seed)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        output = arguments.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
