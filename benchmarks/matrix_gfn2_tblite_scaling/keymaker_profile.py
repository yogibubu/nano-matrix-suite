#!/usr/bin/env python3
"""One resident MATRIX-GFN2 call profiled through the KEYMAKER gateway."""

from __future__ import annotations

import cProfile
import json
import os
from pathlib import Path
import pstats
import sys

from keymaker_matched_resident import displaced, water_chain


def main(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if os.environ.get("MATRIX_AUTHORIZED_THREADS_PER_PROCESS") != "1":
        raise RuntimeError("the profiler requires one KEYMAKER-authorized thread")
    options = request["options"]
    natoms = int(options.get("atoms", 96))
    atoms, _numbers, coordinates = water_chain(natoms)
    from matrix_gfn2 import GFN2Calculator

    calculator = GFN2Calculator(atoms)
    calculator.evaluate(coordinates, compute_cm5=False, compute_bond_orders=False)
    profiler = cProfile.Profile()
    profiler.enable()
    result = calculator.evaluate(
        displaced(coordinates, 0), compute_cm5=False, compute_bond_orders=False
    )
    profiler.disable()
    statistics = pstats.Stats(profiler)
    rows = []
    for (filename, line, function), values in statistics.stats.items():
        primitive, calls, total, cumulative, _callers = values
        rows.append(
            {
                "file": filename,
                "line": line,
                "function": function,
                "primitive_calls": primitive,
                "calls": calls,
                "total_seconds": total,
                "cumulative_seconds": cumulative,
            }
        )
    rows.sort(key=lambda item: item["cumulative_seconds"], reverse=True)
    payload = {
        "schema": "matrix.keymaker.matrix_gfn2_profile.v1",
        "status": "complete",
        "atoms": natoms,
        "iterations": result.iterations,
        "telemetry": result.telemetry.to_dict() if result.telemetry is not None else None,
        "top_cumulative": rows[:80],
    }
    target = Path(request["expected_result"]).expanduser().resolve()
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: keymaker_profile.py REQUEST.json")
    raise SystemExit(main(Path(sys.argv[1]).expanduser().resolve()))
