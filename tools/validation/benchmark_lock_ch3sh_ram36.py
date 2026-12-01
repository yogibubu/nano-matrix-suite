#!/usr/bin/env python3
"""Benchmark cached RAM36 assembly and parallel CH3SH diagonalization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages/matrix-rovib/src"))

from matrix_rovib import (  # noqa: E402
    RAM36OperatorParameter,
    RAMOneTopParameters,
    ram36_factorized_terms,
    ram36_factorized_terms_many,
    solve_ram_one_top_k_contracted,
)
from matrix_rovib.native_rotor import angular_momentum_operators  # noqa: E402
from matrix_rovib import ram as ram_module  # noqa: E402


def _best_time(function, repeats: int) -> tuple[float, object]:
    best = float("inf")
    result: object = None
    for _ in range(repeats):
        started = time.perf_counter()
        current = function()
        best = min(best, time.perf_counter() - started)
        result = current
    return best, result


def _maximum_factor_difference(left: object, right: object) -> float:
    left_items = tuple(left)  # type: ignore[arg-type]
    right_items = tuple(right)  # type: ignore[arg-type]
    if len(left_items) != len(right_items):
        return float("inf")
    maximum = 0.0
    for lhs, rhs in zip(left_items, right_items, strict=True):
        maximum = max(
            maximum,
            abs(float(lhs[0]) - float(rhs[0])),
            float(np.max(np.abs(lhs[1] - rhs[1]))),
            float(np.max(np.abs(lhs[2] - rhs[2]))),
        )
    return maximum


def _maximum_energy_difference(left: object, right: object) -> float:
    return max(
        float(np.max(np.abs(left.blocks[J].energies_MHz - right.blocks[J].energies_MHz)))
        for J in left.blocks
    )


def _maximum_sector_energy_difference(
    constant: object,
    adaptive: object,
    retained_by_J: dict[int, int],
) -> float:
    """Compare the common low-energy spectrum without mixing A/E ordering."""

    maximum = 0.0
    for J, retained in retained_by_J.items():
        for symmetry in ("A", "E+"):
            constant_energies = np.asarray(
                [
                    level.energy_MHz
                    for level in constant.blocks[J].levels
                    if level.lam_symmetry == symmetry
                ][:retained]
            )
            adaptive_energies = np.asarray(
                [
                    level.energy_MHz
                    for level in adaptive.blocks[J].levels
                    if level.lam_symmetry == symmetry
                ]
            )
            if len(constant_energies) != retained or len(adaptive_energies) != retained:
                return float("inf")
            maximum = max(
                maximum,
                float(np.max(np.abs(constant_energies - adaptive_energies))),
            )
    return maximum


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assembly-j", type=int, default=30)
    parser.add_argument("--solve-j-max", type=int, default=10)
    parser.add_argument("--retention-j-max", type=int, default=30)
    parser.add_argument("--retained-torsional-states", type=int, default=5)
    parser.add_argument("--derivative-j", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs/reports/lock_ch3sh_ram36_performance_20261016.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    payload = json.loads(
        (ROOT / "examples/lock/ch3sh_ram36_2019/parameters_2019.json").read_text()
    )["LOCK_model"]
    base = RAMOneTopParameters.from_cm1(**payload["base_parameters_cm-1"])
    higher = tuple(
        RAM36OperatorParameter.from_dict(item)
        for item in payload["higher_order_parameters"]
    )
    terms = tuple(term for parameter in higher for term in parameter.terms())

    angular = angular_momentum_operators(args.assembly_j)
    torsional_momentum = np.diag(np.arange(-20, 21, dtype=float)).astype(complex)

    def legacy_assembly():
        return tuple(
            factor
            for term in terms
            for factor in ram36_factorized_terms(
                term,
                torsional_momentum=torsional_momentum,
                angular_momenta=angular,
            )
        )

    def cached_assembly():
        return ram36_factorized_terms_many(
            terms,
            torsional_momentum=torsional_momentum,
            angular_momenta=angular,
        )

    legacy_seconds, legacy = _best_time(legacy_assembly, args.repeats)
    cached_seconds, cached = _best_time(cached_assembly, args.repeats)

    solve_arguments = dict(
        parameters=base,
        j_values=range(args.solve_j_max + 1),
        k_truncation=20,
        torsional_states_per_symmetry=15,
        levels_per_symmetry=3 * (2 * args.solve_j_max + 1),
        higher_order_parameters=higher,
    )
    serial_seconds, serial = _best_time(
        lambda: solve_ram_one_top_k_contracted(**solve_arguments, workers=1), 1
    )
    parallel_seconds, parallel = _best_time(
        lambda: solve_ram_one_top_k_contracted(**solve_arguments, workers=args.workers), 1
    )

    retained_by_J = {
        J: args.retained_torsional_states * (2 * J + 1)
        for J in range(args.retention_j_max + 1)
    }
    retention_arguments = dict(
        parameters=base,
        j_values=range(args.retention_j_max + 1),
        k_truncation=20,
        torsional_states_per_symmetry=15,
        higher_order_parameters=higher,
        workers=args.workers,
    )
    constant_retention_seconds, constant_retention = _best_time(
        lambda: solve_ram_one_top_k_contracted(
            **retention_arguments,
            levels_per_symmetry=max(retained_by_J.values()),
        ),
        1,
    )
    adaptive_retention_seconds, adaptive_retention = _best_time(
        lambda: solve_ram_one_top_k_contracted(
            **retention_arguments,
            levels_per_symmetry=retained_by_J,
        ),
        1,
    )

    derivative_arguments = dict(
        parameters=base,
        j_values=[args.derivative_j],
        k_truncation=10,
        torsional_states_per_symmetry=11,
        levels_per_symmetry=3 * (2 * args.derivative_j + 1),
        higher_order_parameters=higher,
        compute_parameter_derivatives=True,
        contracted_basis_response=True,
        workers=1,
    )
    optimized_derivative_seconds, optimized_derivatives = _best_time(
        lambda: solve_ram_one_top_k_contracted(**derivative_arguments), 1
    )
    native = ram_module._lock_native
    batch_expectations = native.ram_factorized_expectations
    batch_responses = native.ram_contracted_basis_responses
    delattr(native, "ram_factorized_expectations")
    delattr(native, "ram_contracted_basis_responses")
    try:
        reference_derivative_seconds, reference_derivatives = _best_time(
            lambda: solve_ram_one_top_k_contracted(**derivative_arguments), 1
        )
    finally:
        native.ram_factorized_expectations = batch_expectations
        native.ram_contracted_basis_responses = batch_responses
    derivative_names = optimized_derivatives.blocks[
        args.derivative_j
    ].parameter_derivatives_MHz
    derivative_difference = max(
        float(
            np.max(
                np.abs(
                    optimized_derivatives.blocks[
                        args.derivative_j
                    ].parameter_derivatives_MHz[name]
                    - reference_derivatives.blocks[
                        args.derivative_j
                    ].parameter_derivatives_MHz[name]
                )
            )
        )
        for name in derivative_names
    )
    maximum_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_MiB = maximum_rss / (1024.0**2 if sys.platform == "darwin" else 1024.0)

    metrics = {
        "parameter_count": 9 + len(higher),
        "expanded_operator_term_count": len(terms),
        "factor_count": len(cached),
        "assembly_legacy_seconds": legacy_seconds,
        "assembly_cached_seconds": cached_seconds,
        "assembly_speedup": legacy_seconds / cached_seconds,
        "assembly_maximum_factor_difference": _maximum_factor_difference(legacy, cached),
        "serial_solve_seconds": serial_seconds,
        "parallel_solve_seconds": parallel_seconds,
        "parallel_speedup": serial_seconds / parallel_seconds,
        "serial_parallel_maximum_energy_difference_MHz": _maximum_energy_difference(
            serial, parallel
        ),
        "constant_retention_seconds": constant_retention_seconds,
        "adaptive_retention_seconds": adaptive_retention_seconds,
        "adaptive_retention_speedup": (
            constant_retention_seconds / adaptive_retention_seconds
        ),
        "adaptive_retention_maximum_sector_energy_difference_MHz": (
            _maximum_sector_energy_difference(
                constant_retention, adaptive_retention, retained_by_J
            )
        ),
        "hermiticity_error_MHz": max(
            serial.hermiticity_error_MHz, parallel.hermiticity_error_MHz
        ),
        "derivative_reference_seconds": reference_derivative_seconds,
        "derivative_optimized_seconds": optimized_derivative_seconds,
        "derivative_speedup": reference_derivative_seconds / optimized_derivative_seconds,
        "derivative_maximum_absolute_difference": derivative_difference,
        "process_peak_rss_MiB": peak_rss_MiB,
    }
    acceptance = {
        "all_124_parameters_loaded": metrics["parameter_count"] == 124,
        "cached_assembly_equivalent": metrics["assembly_maximum_factor_difference"] < 1.0e-12,
        "cached_assembly_faster": metrics["assembly_speedup"] > 1.2,
        "parallel_solve_equivalent": metrics[
            "serial_parallel_maximum_energy_difference_MHz"
        ]
        < 1.0e-8,
        "parallel_solve_faster": metrics["parallel_speedup"] > 1.2,
        "adaptive_retention_equivalent": metrics[
            "adaptive_retention_maximum_sector_energy_difference_MHz"
        ]
        < 1.0e-6,
        "adaptive_retention_faster": metrics["adaptive_retention_speedup"] > 1.1,
        "derivative_kernels_equivalent": metrics[
            "derivative_maximum_absolute_difference"
        ]
        < 1.0e-6,
        "derivative_kernels_faster": metrics["derivative_speedup"] > 2.0,
        "hermitian": metrics["hermiticity_error_MHz"] < 1.0e-7,
    }
    report = {
        "schema": "matrix.lock.ch3sh_ram36_performance.v1",
        "configuration": {
            "assembly_J": args.assembly_j,
            "solve_J_max": args.solve_j_max,
            "retention_J_max": args.retention_j_max,
            "retained_torsional_states": args.retained_torsional_states,
            "derivative_J": args.derivative_j,
            "parallel_workers": args.workers,
            "assembly_repeats": args.repeats,
        },
        "metrics": metrics,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
        "timing_note": "Best wall time; correctness gates use matrix and energy equivalence.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "LOCK CH3SH RAM36 performance: "
        f"assembly {metrics['assembly_speedup']:.2f}x, "
        f"parallel {metrics['parallel_speedup']:.2f}x, "
        f"adaptive retention {metrics['adaptive_retention_speedup']:.2f}x, "
        f"derivatives {metrics['derivative_speedup']:.2f}x; "
        f"{sum(acceptance.values())}/{len(acceptance)} gates passed"
    )
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
