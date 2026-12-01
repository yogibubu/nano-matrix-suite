#!/usr/bin/env python3
"""Repeated two-geometry audit of metric-local occupied relaxation.

The opt-in route still needs a dense source seed and a dense Fock/gradient at
the target. It is compared against independently timed dense/TBLite calls and
a tighter dense target solely for energy/gradient certification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.localized_molecular_orbitals import localize_molecular_orbitals
from matrix_gfn2.occupied_analytic_gradient import prepare_occupied_analytic_gradient
from matrix_gfn2.occupied_local_subspace import (
    MetricOccupiedSubspace, relax_metric_occupied_subspace,
    relax_metric_occupied_subspace_lbfgs,
)

from occupied_subspace_end_to_end import _case, _dense, _tblite


def _metric_local(
    symbols, initial, target, residual_tolerance, localization_backend,
    optimizer,
):
    started = perf_counter()
    calculator = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    source = calculator.evaluate(
        initial, compute_bond_orders=False, collect_telemetry=False,
        retain_orbitals=True,
    )
    state = source.orbital_state
    if not source.converged or state is None:
        raise RuntimeError("occupied source seed did not converge")
    occupations = state.alpha_occupations + state.beta_occupations
    if not np.all((occupations < 1.0e-9) | (abs(occupations - 2.0) < 1.0e-9)):
        raise RuntimeError("metric-local audit requires integer occupations")
    occupied = int(np.count_nonzero(occupations > 1.0))
    localized = localize_molecular_orbitals(
        state.coefficients, state.overlap, state.ao_atom, occupations,
        maximum_sweeps=8, population_scheme="cholesky",
        backend=localization_backend,
    )
    coefficients = localized.coefficients[:, :occupied].copy()
    atoms = state.ao_atom
    natoms = int(np.max(atoms)) + 1
    for column in range(occupied):
        population = np.bincount(
            atoms, weights=coefficients[:, column] ** 2, minlength=natoms,
        )
        keep = population >= 1.0e-10 * float(np.sum(population))
        keep[int(np.argmax(population))] = True
        coefficients[~keep[atoms], column] = 0.0
    source_seconds = perf_counter() - started

    started = perf_counter()
    worker = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    overlap, fock_and_energy, analytic_gradient = (
        prepare_occupied_analytic_gradient(worker, target)
    )
    current = MetricOccupiedSubspace.from_dense(
        coefficients, overlap, atoms,
    )
    initial_fill = current.fill_fraction
    stages = []
    relax = (
        relax_metric_occupied_subspace_lbfgs
        if optimizer == "lbfgs" else relax_metric_occupied_subspace
    )
    for threshold, radius in (
        (1.0e-10, 5.0), (1.0e-12, 5.0), (1.0e-14, 5.0),
        (1.0e-16, 5.0), (1.0e-16, 7.5), (1.0e-16, 10.0),
    ):
        local = relax(
            current, overlap, target, fock_and_energy,
            radius_angstrom=radius, support_threshold=threshold,
            maximum_cycles=100, residual_tolerance=residual_tolerance,
        )
        stages.append({
            "support_threshold": threshold,
            "radius_angstrom": radius,
            "cycles": local.cycles,
            "residual": local.maximum_stationarity_residual,
            "fill_fraction": local.final_fill_fraction,
        })
        current = local.subspace
        if local.converged:
            break
    if not local.converged:
        return {
            "source_seconds": source_seconds,
            "target_seconds": perf_counter() - started,
            "converged": False, "stages": stages,
        }
    energy, gradient = analytic_gradient(current)
    target_seconds = perf_counter() - started
    return {
        "source_seconds": source_seconds,
        "target_seconds": target_seconds,
        "total_seconds": source_seconds + target_seconds,
        "converged": True,
        "initial_fill_fraction": initial_fill,
        "final_fill_fraction": current.fill_fraction,
        "occupied_residual": local.maximum_stationarity_residual,
        "metric_error": current.metric_error(overlap),
        "energy_hartree": float(energy),
        "gradient": gradient,
        "stages": stages,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=(
        "aspirin", "seven_waters", "glycine8", "glycine12",
        "glycine16", "glycine24", "glycine32", "glycine64",
    ),
                        default="glycine8")
    parser.add_argument("--residual-tolerance", type=float, default=1.0e-7)
    parser.add_argument("--localization-backend", choices=("python", "numba"),
                        default="python")
    parser.add_argument("--optimizer", choices=("descent", "lbfgs"),
                        default="descent")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 3 or not 0.0 < args.residual_tolerance < 1.0:
        parser.error("use at least three campaigns and a valid residual tolerance")
    if args.system in (
        "glycine12", "glycine16", "glycine24", "glycine32", "glycine64",
    ):
        path = (Path(__file__).resolve().parents[2] / "tests/data"
                / f"occupied_{args.system}_extended.xyz")
        lines = path.read_text(encoding="utf-8").splitlines()
        symbols = tuple(line.split()[0] for line in lines[2:])
        initial = np.asarray([
            [float(value) for value in line.split()[1:]] for line in lines[2:]
        ])
        table = {"H": 1, "C": 6, "N": 7, "O": 8}
        numbers = np.asarray([table[symbol] for symbol in symbols], dtype=np.int32)
        target = initial.copy()
        target[3, 1] += 0.02
    else:
        symbols, numbers, initial, target = _case(args.system)
    import matrix_gfn2.interface  # noqa: F401
    import tblite.interface  # noqa: F401
    with threadpool_limits(1):
        pools = threadpool_info()
        if any(item["num_threads"] != 1 for item in pools):
            raise RuntimeError("a numerical pool escaped the one-thread limit")
        records = []
        for campaign in range(args.repeats):
            order = (
                ("dense", "tblite", "metric_local")
                if campaign % 2 == 0
                else ("metric_local", "tblite", "dense")
            )
            measured = {}
            for backend in order:
                if backend == "dense":
                    measured[backend] = _dense(symbols, initial, target)
                elif backend == "tblite":
                    measured[backend] = _tblite(numbers, initial, target)
                else:
                    measured[backend] = _metric_local(
                        symbols, initial, target, args.residual_tolerance,
                        args.localization_backend, args.optimizer,
                    )
            records.append({"campaign": campaign + 1, **measured})
        strict = GFN2Calculator(
            symbols, scf_convergence_mode="tblite",
            scf_energy_tolerance_hartree=1.0e-9,
            scf_mixer_tolerance=1.0e-7,
        ).evaluate(target, compute_bond_orders=False, collect_telemetry=False)
        for record in records:
            for backend, item in record.items():
                if backend == "campaign":
                    continue
                gradient = item.pop("gradient", None)
                if gradient is not None:
                    item["energy_error_from_strict_dense_hartree"] = (
                        item["energy_hartree"] - strict.energy_hartree
                    )
                    item["gradient_max_error_from_strict_dense_hartree_per_bohr"] = (
                        float(np.max(abs(gradient - strict.gradient_hartree_per_bohr)))
                    )
            local = record["metric_local"]
            local["passes_error_budget"] = bool(
                local["converged"]
                and abs(local["energy_error_from_strict_dense_hartree"]) <= 1.0e-7
                and local["gradient_max_error_from_strict_dense_hartree_per_bohr"]
                <= 1.0e-6
            )
    summary = {
        "schema": "fast_xtb.occupied_metric_relaxation_audit.v1",
        "geometry": args.system + ", +0.02 Angstrom y shift on atom index 3",
        "atoms": len(symbols),
        "aos": len(GFN2Calculator(symbols)._basis_template.spherical_atom),
        "effective_threadpools": pools,
        "scc_targets": {"energy_hartree": 1.0e-6, "mixer_rms": 2.0e-5},
        "occupied_residual_tolerance": args.residual_tolerance,
        "localization_backend": args.localization_backend,
        "optimizer": args.optimizer,
        "strict_reference_targets": {"energy_hartree": 1.0e-9, "mixer_rms": 1.0e-7},
        "local_error_budget": {
            "energy_hartree": 1.0e-7,
            "maximum_gradient_hartree_per_bohr": 1.0e-6,
        },
        "all_campaigns_pass_error_budget": all(
            row["metric_local"]["passes_error_budget"] for row in records
        ),
        "campaigns": records,
        "medians": {
            backend: {
                key: median(row[backend][key] for row in records)
                for key in ("target_seconds", "total_seconds")
                if all(key in row[backend] for row in records)
            } for backend in ("dense", "tblite", "metric_local")
        },
        "limitation": (
            "Metric-local route uses a dense initial eigensolve, dense occupied "
            "metric inverse, and dense GFN2 Fock/gradient. It is opt-in and does "
            "not establish a sparse crossover or linear scaling."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["medians"], indent=2))
    for row in records:
        local = row["metric_local"]
        print(row["campaign"], local["converged"], local.get("occupied_residual"),
              local.get("final_fill_fraction"),
              local.get("energy_error_from_strict_dense_hartree"),
              local.get("gradient_max_error_from_strict_dense_hartree_per_bohr"))


if __name__ == "__main__":
    main()
