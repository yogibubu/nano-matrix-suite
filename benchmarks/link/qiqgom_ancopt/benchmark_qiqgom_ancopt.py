#!/usr/bin/env python3
"""Reproducible QIQGOM versus ANCopt geometry-optimization benchmark.

Both methods receive the same geometry and convergence options.  The driver
does not parse method-specific output beyond an optional iteration marker;
this keeps the comparison usable with locally installed QIQGOM/ANCopt builds.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import time
from pathlib import Path

ITERATION_RE = re.compile(r"(?:iteration|iter(?:ation)?)[^0-9]*(\d+)", re.I)


def run(label: str, command: str, geometry: Path, timeout: float) -> dict[str, object]:
    argv = shlex.split(command) + [str(geometry)]
    started = time.perf_counter()
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    elapsed = time.perf_counter() - started
    output = completed.stdout + "\n" + completed.stderr
    iterations = [int(match.group(1)) for match in ITERATION_RE.finditer(output)]
    return {
        "method": label,
        "command": argv,
        "geometry": str(geometry.resolve()),
        "returncode": completed.returncode,
        "converged": completed.returncode == 0,
        "wall_seconds": elapsed,
        "iterations": max(iterations) if iterations else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("--qiqgom-cmd", required=True, help="QIQGOM executable and fixed options")
    parser.add_argument("--ancopt-cmd", required=True, help="ANCopt executable and fixed options")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.geometry.is_file():
        parser.error(f"geometry does not exist: {args.geometry}")
    records = [
        run("QIQGOM", args.qiqgom_cmd, args.geometry, args.timeout),
        run("ANCopt", args.ancopt_cmd, args.geometry, args.timeout),
    ]
    payload = {
        "schema": "matrix.link.qiqgom_ancopt_benchmark.v1",
        "convergence_protocol": "caller-supplied identical thresholds",
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if all(record["converged"] for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
