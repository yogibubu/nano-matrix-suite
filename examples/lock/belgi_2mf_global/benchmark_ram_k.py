#!/usr/bin/env python3
"""Benchmark the compiled, parallel K-dependent RAM solver."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import time

import numpy as np

from matrix_rovib import RAMOneTopParameters, solve_ram_one_top_k_contracted
import matrix_rovib.ram as ram_module


FIT_DERIVATIVES = (
    "A", "B", "C", "D_ab", "Delta_J", "Delta_JK", "Delta_K", "delta_J",
    "delta_K", "V3", "V6", "rho", "k5", "Fv", "c2", "Delta_ab", "Lv",
    "Gv", "k4", "Nv", "HK",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--j-max", type=int, default=70)
    parser.add_argument("--parallel-workers", type=int, default=4)
    args = parser.parse_args()
    if args.j_max < 1 or args.parallel_workers < 2:
        raise ValueError("j-max must be positive and parallel-workers at least two")

    directory = Path(__file__).resolve().parent
    reference = json.loads((directory / "belgi_s1.json").read_text(encoding="utf-8"))
    parameters = RAMOneTopParameters.from_cm1(**reference["parameters"])
    solutions = []
    timings = []
    for workers in (1, args.parallel_workers):
        started = time.perf_counter()
        solution = solve_ram_one_top_k_contracted(
            parameters,
            j_values=range(args.j_max + 1),
            k_truncation=10,
            torsional_states_per_symmetry=9,
            levels_per_symmetry=3 * (2 * args.j_max + 1),
            workers=workers,
            compute_parameter_derivatives=True,
            parameter_derivative_names=FIT_DERIVATIVES,
        )
        timings.append(time.perf_counter() - started)
        solutions.append(solution)

    serial, parallel = solutions
    energy_error = max(
        float(np.max(np.abs(serial.blocks[J].energies_MHz - parallel.blocks[J].energies_MHz)))
        for J in serial.blocks
    )
    derivative_error = max(
        float(
            np.max(
                np.abs(
                    serial.blocks[J].parameter_derivatives_MHz[name]
                    - parallel.blocks[J].parameter_derivatives_MHz[name]
                )
            )
        )
        for J in serial.blocks
        for name in serial.blocks[J].parameter_derivatives_MHz
    )
    parity_J = min(20, args.j_max)
    native_reference = serial.blocks[parity_J]
    native_module = ram_module._lock_native
    try:
        ram_module._lock_native = None
        fallback = solve_ram_one_top_k_contracted(
            parameters,
            j_values=(parity_J,),
            k_truncation=10,
            torsional_states_per_symmetry=9,
            levels_per_symmetry=3 * (2 * args.j_max + 1),
            compute_parameter_derivatives=True,
            parameter_derivative_names=FIT_DERIVATIVES,
        ).blocks[parity_J]
    finally:
        ram_module._lock_native = native_module
    native_fallback_energy_error = float(
        np.max(np.abs(native_reference.energies_MHz - fallback.energies_MHz))
    )
    native_fallback_derivative_error = max(
        float(
            np.max(
                np.abs(
                    native_reference.parameter_derivatives_MHz[name]
                    - fallback.parameter_derivatives_MHz[name]
                )
            )
        )
        for name in native_reference.parameter_derivatives_MHz
    )
    native_fallback_relative_derivative_error = max(
        float(
            np.max(
                np.abs(
                    native_reference.parameter_derivatives_MHz[name]
                    - fallback.parameter_derivatives_MHz[name]
                )
            )
            / max(float(np.max(np.abs(fallback.parameter_derivatives_MHz[name]))), 1.0)
        )
        for name in native_reference.parameter_derivatives_MHz
    )
    payload = {
        "schema": "matrix.lock.ram_k_performance.v1",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "configuration": {
            "j_max": args.j_max,
            "k_truncation": 10,
            "torsional_states_per_symmetry": 9,
            "retained_levels_per_symmetry": 3 * (2 * args.j_max + 1),
            "parameter_derivatives": True,
            "native_acceleration": parallel.native_acceleration,
            "parallel_workers": args.parallel_workers,
        },
        "timings_seconds": {"serial": timings[0], "parallel": timings[1]},
        "parallel_speedup": timings[0] / timings[1],
        "parity": {
            "maximum_energy_difference_MHz": energy_error,
            "maximum_derivative_difference": derivative_error,
            "native_fallback_J": parity_J,
            "maximum_native_fallback_energy_difference_MHz": native_fallback_energy_error,
            "maximum_native_fallback_derivative_difference": native_fallback_derivative_error,
            "maximum_native_fallback_relative_derivative_difference": (
                native_fallback_relative_derivative_error
            ),
            "hermiticity_error_MHz": parallel.hermiticity_error_MHz,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"RAM K J<= {args.j_max}: {timings[0]:.3f} s serial, "
        f"{timings[1]:.3f} s parallel, {timings[0] / timings[1]:.2f}x"
    )
    passed = (
        energy_error < 1.0e-7
        and derivative_error < 1.0e-6
        and native_fallback_energy_error < 1.0e-7
        and native_fallback_relative_derivative_error < 1.0e-10
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
