#!/usr/bin/env python3
"""Measure cold/warm CALPGM scaling with explicit BLAS thread control."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np

from matrix_rovib import (
    EigensolverWorkspace,
    compile_calpgm_block,
    read_calpgm_aggregate_map,
    read_calpgm_parameters,
    solve_calpgm_native,
)


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/lock"


def _timed(function):
    started = time.perf_counter()
    result = function()
    return time.perf_counter() - started, result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--F-values", default="12,17,19,20")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--levels", type=int, default=64)
    parser.add_argument("--n-max", type=int, default=18)
    parser.add_argument("--matrix-free-threshold", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    f_values = tuple(int(value) for value in args.F_values.split(","))
    model = read_calpgm_parameters(FIXTURES / "ch3o_2025_spfit.par")
    aggregate = read_calpgm_aggregate_map(FIXTURES / "ch3o_2025_spfit.fit")
    rows = []
    for F in f_values:
        compile_seconds, compiled = _timed(lambda: compile_calpgm_block(
            model, F, aggregate_map=aggregate, n_max=args.n_max,
        ))
        cache = {F: compiled}
        workspace = EigensolverWorkspace()
        cold_seconds, cold = _timed(lambda: solve_calpgm_native(
            model,
            F_values=(F,),
            aggregate_map=aggregate,
            levels_per_block=args.levels,
            workers=args.workers,
            blas_threads=1,
            matrix_free_threshold=args.matrix_free_threshold,
            compiled_blocks=cache,
            workspace=workspace,
            n_max=args.n_max,
        ))
        warm_seconds, warm = _timed(lambda: solve_calpgm_native(
            model,
            F_values=(F,),
            aggregate_map=aggregate,
            levels_per_block=args.levels,
            workers=args.workers,
            blas_threads=1,
            matrix_free_threshold=args.matrix_free_threshold,
            compiled_blocks=cache,
            workspace=workspace,
            n_max=args.n_max,
        ))
        error = float(np.max(np.abs(
            cold.blocks[0].energies_MHz - warm.blocks[0].energies_MHz
        ), initial=0.0))
        rows.append({
            "F": F,
            "dimension": cold.blocks[0].dimension,
            "retained_levels": len(cold.blocks[0].energies_MHz),
            "compile_seconds": compile_seconds,
            "cold_solve_seconds": cold_seconds,
            "cold_compile_and_solve_seconds": compile_seconds + cold_seconds,
            "warm_cached_solve_seconds": warm_seconds,
            "cold_over_warm": cold_seconds / max(warm_seconds, 1.0e-12),
            "compile_and_cold_over_warm": (
                compile_seconds + cold_seconds
            ) / max(warm_seconds, 1.0e-12),
            "warm_reused_subspace": warm.blocks[0].reused_subspace,
            "maximum_cold_residual_MHz": float(np.max(
                cold.blocks[0].residual_norms_MHz, initial=0.0
            )),
            "maximum_warm_residual_MHz": float(np.max(
                warm.blocks[0].residual_norms_MHz, initial=0.0
            )),
            "maximum_cached_spectrum_error_MHz": error,
        })
    payload = {
        "schema": "matrix.lock.calpgm_scaling_benchmark.v1",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "workers": args.workers,
        "blas_threads": 1,
        "n_max": args.n_max,
        "levels_per_block": args.levels,
        "matrix_free_threshold": args.matrix_free_threshold,
        "compiled_block_cache": True,
        "rows": rows,
    }
    payload["passed"] = bool(
        rows
        and all(row["maximum_cached_spectrum_error_MHz"] < 1.0e-6 for row in rows)
        and all(row["maximum_warm_residual_MHz"] < 1.0e-6 for row in rows)
        and all(row["warm_cached_solve_seconds"] > 0.0 for row in rows)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        "CALPGM scaling: "
        + ", ".join(
            f"F={row['F']} dim={row['dimension']} "
            f"cold/warm={row['cold_over_warm']:.2f}x"
            for row in rows
        )
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
