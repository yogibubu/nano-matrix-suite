#!/usr/bin/env python3
"""Benchmark the production coupled-F CALPGM runtime and symmetry split."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
from matrix_rovib import (assemble_calpgm_coupled_block, calpgm_coupled_operator_expectations,
    compile_calpgm_block, lock_native_available, read_calpgm_aggregate_map,
    read_calpgm_parameters, solve_calpgm_native)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAR = ROOT / "tests/fixtures/lock/ch3o_2025_spfit.par"
DEFAULT_FIT = ROOT / "tests/fixtures/lock/ch3o_2025_spfit.fit"
def elapsed(function):
    started = time.perf_counter(); result = function()
    return time.perf_counter() - started, result
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--par", type=Path, default=DEFAULT_PAR)
    parser.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--F", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    model = read_calpgm_parameters(args.par); aggregate = read_calpgm_aggregate_map(args.fit)
    compile_seconds, block = elapsed(lambda: compile_calpgm_block(model, args.F, aggregate_map=aggregate))
    dense_seconds, dense = elapsed(lambda: assemble_calpgm_coupled_block(block.coupled_block))
    ids = np.asarray(block.coupled_block.symmetry_block_ids, dtype=int)
    sectors = tuple(np.flatnonzero(ids == value) for value in sorted(set(ids.tolist())))
    unsplit_seconds, unsplit = elapsed(lambda: np.linalg.eigvalsh(dense))
    split_seconds, split_parts = elapsed(lambda: tuple(
        np.linalg.eigvalsh(dense[np.ix_(index, index)]) for index in sectors))
    split = np.sort(np.concatenate(split_parts), kind="stable")
    production_seconds, solution = elapsed(lambda: solve_calpgm_native(
        model, F_values=(args.F,), aggregate_map=aggregate, levels_per_block=None,
        workers=args.workers, matrix_free_threshold=max(1, block.dimension)))
    names, jacobian = calpgm_coupled_operator_expectations(
        solution.compiled_blocks[args.F].coupled_block, solution.blocks[0].vectors)
    spectrum_error = float(np.max(np.abs(split - unsplit), initial=0.0))
    production_error = float(np.max(np.abs(solution.blocks[0].energies_MHz - unsplit), initial=0.0))
    maximum_residual = float(np.max(solution.blocks[0].residual_norms_MHz, initial=0.0))
    payload = {
        "schema": "matrix.lock.calpgm_runtime_benchmark.v1",
        "source": str(args.par.relative_to(ROOT)), "aggregate_map_source": str(args.fit.relative_to(ROOT)),
        "F": args.F, "dimension": block.dimension,
        "symmetry_sector_dimensions": [len(value) for value in sectors],
        "operator_count": len(block.coupled_block.operators), "root_count": len(solution.blocks[0].energies_MHz),
        "workers": args.workers, "native_extension": lock_native_available(),
        "compiled_wigner": lock_native_available(),
        "timing_seconds": {"compile_wigner_coupled_block": compile_seconds, "assemble_dense": dense_seconds,
            "unsplit_dense_diagonalization": unsplit_seconds,
            "symmetry_split_dense_diagonalization": split_seconds,
            "production_compile_assemble_parallel_solve": production_seconds},
        "metrics": {"symmetry_speedup": unsplit_seconds / max(split_seconds, 1.0e-12),
            "split_vs_unsplit_maximum_error_MHz": spectrum_error,
            "production_vs_unsplit_maximum_error_MHz": production_error,
            "maximum_eigen_residual_MHz": maximum_residual,
            "jacobian_shape": list(jacobian.shape), "jacobian_parameter_count": len(names),
            "jacobian_finite": bool(np.all(np.isfinite(jacobian)))}}
    payload["passed"] = bool(spectrum_error < 1.0e-6 and production_error < 1.0e-6
        and maximum_residual < 1.0e-4 and payload["metrics"]["jacobian_finite"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"CALPGM F={args.F}: dim={block.dimension}, sectors={payload['symmetry_sector_dimensions']}, "
          f"speedup={payload['metrics']['symmetry_speedup']:.2f}x, error={production_error:.3e} MHz")
    return int(args.check and not payload["passed"])
if __name__ == "__main__":
    raise SystemExit(main())
