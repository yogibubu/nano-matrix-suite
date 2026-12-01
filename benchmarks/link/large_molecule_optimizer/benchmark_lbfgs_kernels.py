#!/usr/bin/env python3
"""Measure LINK L-BFGS storage and two-loop cost in fresh processes."""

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


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages" / "matrix-link" / "src"))

from matrix_link.optimizer_limited_memory import LimitedMemoryBFGS  # noqa: E402


SCHEMA = "matrix.link.large_molecule_lbfgs_profile.v1"


def _run_child(dimension: int, history: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    state = LimitedMemoryBFGS(dimension, max_history=history)
    update_seconds = 0.0
    for _index in range(history):
        step = rng.standard_normal(dimension)
        difference = (0.5 + rng.random(dimension)) * step
        started = perf_counter()
        status = state.update(step, difference)
        update_seconds += perf_counter() - started
        if status != "accepted":
            raise RuntimeError(status)
    gradient = rng.standard_normal(dimension)
    started = perf_counter()
    direction = state.direction(gradient)
    direction_seconds = perf_counter() - started
    raw_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss = raw_rss if sys.platform == "darwin" else raw_rss * 1024
    return {
        "active_coordinates": dimension,
        "history_size": len(state.steps),
        "stored_secant_bytes": int(
            sum(item.nbytes for item in state.steps)
            + sum(item.nbytes for item in state.gradient_differences)
        ),
        "mean_update_seconds": update_seconds / history,
        "direction_seconds": direction_seconds,
        "direction_status": direction.status,
        "peak_rss_bytes": peak_rss,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=(512, 1024, 1536, 2048, 3072, 4096, 8192, 16384),
    )
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--child-size", type=int, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.child_size is not None:
        print(
            json.dumps(
                _run_child(arguments.child_size, arguments.history, arguments.seed),
                sort_keys=True,
            )
        )
        return 0
    if arguments.history <= 0 or any(size <= 0 for size in arguments.sizes):
        raise SystemExit("sizes and history must be positive")
    records = []
    for index, size in enumerate(arguments.sizes):
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child-size",
                str(size),
                "--history",
                str(arguments.history),
                "--seed",
                str(arguments.seed + index),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        records.append(json.loads(completed.stdout))
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    payload = {
        "schema": SCHEMA,
        "timing_policy": "report_only_no_cross_host_wall_thresholds",
        "history_limit": arguments.history,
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
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        output = arguments.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
