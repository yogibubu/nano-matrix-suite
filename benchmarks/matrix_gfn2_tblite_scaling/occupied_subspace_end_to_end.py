"""Matched warm two-geometry calls and a separate occupied-only prototype audit.

The dense FAST_XTB and TBLite calls use accuracy 1.0 and the same SCC
thresholds.  The occupied route has a different stationarity test and needs a
prior dense occupied factor, so its timings are diagnostics, not speedups.
All timings include target geometry preparation, energy and analytic gradient.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_info, threadpool_limits

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.localized_molecular_orbitals import localize_molecular_orbitals
from matrix_gfn2.occupied_analytic_gradient import prepare_occupied_analytic_gradient
from matrix_gfn2.occupied_local_subspace import (
    OccupiedSubspace, _pruned_columns, relax_local_occupied_subspace,
)

from keymaker_molecular_dense import BOHR_PER_ANGSTROM, SYSTEMS, geometry
from occupied_subspace_audit import seven_waters


def _case(name: str):
    if name == "seven_waters":
        symbols, xyz = seven_waters()
        numbers = np.asarray([
            {"O": 8, "H": 1}[symbol] for symbol in symbols
        ], dtype=np.int32)
    elif name == "glycine8":
        path = Path(__file__).with_name(
            "occupied_subspace_glycine8_geometry_20261001.json"
        )
        record = json.loads(path.read_text())
        symbols = tuple(record["symbols"])
        xyz = np.asarray(record["coordinates_angstrom"], dtype=float)
        table = {"H": 1, "C": 6, "N": 7, "O": 8}
        numbers = np.asarray([table[symbol] for symbol in symbols], dtype=np.int32)
    else:
        item = next(item for item in SYSTEMS if item[0] == name)
        numbers, xyz, _ = geometry(*item)
        symbols = tuple({1: "H", 6: "C", 7: "N", 8: "O"}[int(n)] for n in numbers)
    target = xyz.copy()
    target[3, 1] += 0.02
    return symbols, numbers, xyz, target


def _dense(symbols, initial, target):
    calculator = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    if not (
        calculator.scf_energy_tolerance_hartree == 1.0e-6
        and calculator.scf_mixer_tolerance == 2.0e-5
        and calculator.maximum_scf_iterations == 250
    ):
        raise RuntimeError("dense SCC limits differ from the frozen protocol")
    started = perf_counter()
    first = calculator.evaluate(
        initial, compute_bond_orders=False, collect_telemetry=False,
    )
    first_seconds = perf_counter() - started
    started = perf_counter()
    result = calculator.evaluate(
        target, compute_bond_orders=False, collect_telemetry=False,
    )
    target_seconds = perf_counter() - started
    return {
        "initial_seconds": first_seconds,
        "target_seconds": target_seconds,
        "total_seconds": first_seconds + target_seconds,
        "initial_iterations": first.iterations,
        "target_iterations": result.iterations,
        "energy_hartree": float(result.energy_hartree),
        "gradient": result.gradient_hartree_per_bohr,
    }


def _tblite(numbers, initial, target):
    from tblite.interface import Calculator

    calculator = Calculator("GFN2-xTB", numbers, initial * BOHR_PER_ANGSTROM)
    calculator.set("verbosity", 0)
    calculator.set("accuracy", 1.0)
    started = perf_counter()
    first = calculator.singlepoint()
    first_seconds = perf_counter() - started
    calculator.update(positions=target * BOHR_PER_ANGSTROM)
    started = perf_counter()
    result = calculator.singlepoint(first)
    target_seconds = perf_counter() - started
    return {
        "initial_seconds": first_seconds,
        "target_seconds": target_seconds,
        "total_seconds": first_seconds + target_seconds,
        "energy_hartree": float(result.get("energy")),
        "gradient": np.asarray(result.get("gradient")),
    }


def _occupied(symbols, initial, target):
    started = perf_counter()
    calculator = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    first = calculator.evaluate(
        initial, compute_bond_orders=False, collect_telemetry=False,
        retain_orbitals=True,
    )
    if not first.converged or first.orbital_state is None:
        raise RuntimeError("occupied initial dense seed did not converge")
    state = first.orbital_state
    occupation = state.alpha_occupations + state.beta_occupations
    if not np.all((occupation < 1.0e-9) | (abs(occupation - 2.0) < 1.0e-9)):
        raise RuntimeError("occupied benchmark needs integer occupations")
    noccupied = int(np.count_nonzero(occupation > 1.0))
    localized = localize_molecular_orbitals(
        state.coefficients, state.overlap, state.ao_atom, occupation,
        maximum_sweeps=8, population_scheme="cholesky",
    )
    source, _ = _pruned_columns(
        OccupiedSubspace.from_dense(
            localized.coefficients[:, :noccupied], state.ao_atom,
        ), state.overlap, 1.0e-12, noccupied,
    )
    initial_seconds = perf_counter() - started
    started = perf_counter()
    worker = GFN2Calculator(symbols, scf_convergence_mode="tblite")
    overlap, fock_and_energy, analytic_gradient = (
        prepare_occupied_analytic_gradient(worker, target)
    )
    c = source.coefficients.toarray()
    values, vectors = eigh(c.T @ overlap @ c)
    if values[0] <= 1.0e-10:
        raise RuntimeError("occupied transport lost rank")
    c = c @ ((vectors / np.sqrt(values)) @ vectors.T)
    current, _ = _pruned_columns(
        OccupiedSubspace.from_dense(c, state.ao_atom), overlap,
        1.0e-12, noccupied,
    )
    stages = []
    specifications = [
        (1.0e-12, 5.0), (1.0e-14, 5.0), (1.0e-16, 5.0),
        (1.0e-16, 7.5), (1.0e-16, 10.0),
    ]
    for threshold, radius in specifications:
        local = relax_local_occupied_subspace(
            current, overlap, target, fock_and_energy,
            radius_angstrom=radius, support_threshold=threshold,
            maximum_cycles=100, residual_tolerance=1.0e-7,
        )
        stages.append({
            "support_threshold": threshold, "radius_angstrom": radius,
            "cycles": local.cycles, "residual": local.maximum_stationarity_residual,
        })
        if local.converged:
            break
        current = local.subspace
    if not local.converged:
        return {
            "initial_seconds": initial_seconds,
            "target_seconds": perf_counter() - started,
            "converged": False, "stages": stages,
        }
    energy, gradient = analytic_gradient(local.subspace)
    target_seconds = perf_counter() - started
    return {
        "initial_seconds": initial_seconds,
        "target_seconds": target_seconds,
        "total_seconds": initial_seconds + target_seconds,
        "converged": True,
        "occupied_residual": local.maximum_stationarity_residual,
        "occupied_orthogonality_error": local.subspace.orthogonality_error(overlap),
        "occupied_fill_fraction": local.final_fill_fraction,
        "stages": stages,
        "energy_hartree": energy,
        "gradient": gradient,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", default=[
        "aspirin", "seven_waters", "glycine8",
    ])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 3:
        raise ValueError("at least three repetitions required")
    if int(os.environ.get("MATRIX_GFN2_NATIVE_THREADS", "1")) != 1:
        raise RuntimeError("benchmark requires one FAST_XTB native thread")
    # Load both engines before applying the limit, as in the frozen molecular
    # protocol, so threadpoolctl sees each BLAS/OpenMP runtime.
    from matrix_gfn2.interface import Calculator as _FastCalculator  # noqa: F401
    from tblite.interface import Calculator as _TbliteCalculator  # noqa: F401
    rows = []
    with threadpool_limits(limits=1):
        effective_pools = threadpool_info()
        if any(
            item.get("user_api") in {"openmp", "blas"}
            and int(item.get("num_threads", 1)) != 1
            for item in effective_pools
        ):
            raise RuntimeError("benchmark has an uncontrolled OpenMP/BLAS pool")
        for name in args.systems:
            symbols, numbers, initial, target = _case(name)
            runs = {"fast_xtb_dense": [], "tblite": [], "occupied": []}
            for repeat in range(args.repeats):
                order = ("fast_xtb_dense", "tblite") if repeat % 2 == 0 else (
                    "tblite", "fast_xtb_dense"
                )
                for backend in order:
                    callback = _dense if backend == "fast_xtb_dense" else _tblite
                    arguments = (symbols if backend == "fast_xtb_dense" else numbers)
                    runs[backend].append(callback(arguments, initial, target))
                runs["occupied"].append(_occupied(symbols, initial, target))
            reference = runs["fast_xtb_dense"][-1]
            for backend in ("tblite", "occupied"):
                for result in runs[backend]:
                    if "gradient" not in result:
                        continue
                    difference = result["gradient"] - reference["gradient"]
                    result["energy_difference_from_dense_hartree"] = (
                        result["energy_hartree"] - reference["energy_hartree"]
                    )
                    result["gradient_max_difference_from_dense_hartree_per_bohr"] = (
                        float(np.max(abs(difference)))
                    )
            strict_calculator = GFN2Calculator(
                symbols, scf_convergence_mode="tblite",
                scf_energy_tolerance_hartree=1.0e-9,
                scf_mixer_tolerance=1.0e-7,
            )
            strict = strict_calculator.evaluate(
                target, compute_bond_orders=False, collect_telemetry=False,
            )
            for result in runs["occupied"]:
                if "gradient" not in result:
                    continue
                # The occupied result has a tighter stationarity criterion than
                # the timed dense/TBLite calls.  Certify against a separate
                # tighter dense result without using its timing competitively.
                result["strict_dense_energy_difference_hartree"] = (
                    result["energy_hartree"] - strict.energy_hartree
                )
                result["strict_dense_gradient_max_difference_hartree_per_bohr"] = (
                    float(np.max(abs(
                        result["gradient"] - strict.gradient_hartree_per_bohr
                    )))
                )
                result["accuracy_accepted"] = bool(
                    result["converged"]
                    and abs(result["strict_dense_energy_difference_hartree"])
                    <= 1.0e-7
                    and result[
                        "strict_dense_gradient_max_difference_hartree_per_bohr"
                    ] <= 1.0e-6
                    and result["occupied_orthogonality_error"] <= 1.0e-8
                )
            for backend in ("tblite", "occupied"):
                for result in runs[backend]:
                    result.pop("gradient", None)
            for result in runs["fast_xtb_dense"]:
                del result["gradient"]
            rows.append({
                "system": name,
                "atoms": len(symbols),
                "ao": GFN2Calculator(symbols)._basis_template.norbitals,
                "coordinates_initial_angstrom": initial.tolist(),
                "coordinates_target_angstrom": target.tolist(),
                "strict_dense_reference": {
                    "energy_hartree": strict.energy_hartree,
                    "iterations": strict.iterations,
                    "energy_tolerance_hartree": 1.0e-9,
                    "mixer_tolerance": 1.0e-7,
                },
                "runs": runs,
                "median_target_seconds": {
                    backend: median(run["target_seconds"] for run in records)
                    for backend, records in runs.items()
                },
                "median_total_seconds": {
                    backend: median(run.get("total_seconds", float("nan"))
                                    for run in records)
                    for backend, records in runs.items()
                },
            })
            print(name, rows[-1]["median_target_seconds"], flush=True)
    payload = {
        "schema": "fast_xtb.occupied_end_to_end.v1",
        "systems": rows,
        "protocol": {
            "threads": 1,
            "effective_threadpools": effective_pools,
            "repeats": args.repeats,
            "property": "energy and complete analytic gradient",
            "initial_to_target_change": "atom zero-based 3, y +0.02 angstrom",
            "fast_xtb_and_tblite_accuracy": 1.0,
            "fast_xtb_and_tblite_scc": {
                "energy_change_hartree": 1.0e-6,
                "mixer_residual_rms": 2.0e-5,
                "maximum_iterations": 250,
            },
            "occupied_stop": "Fock stationarity maximum 1e-7; different from SCC mixer residual",
            "occupied_seed": "previous geometry dense occupied orbitals; seed and localization included in total_seconds",
            "timing": "target_seconds includes preparation, energy and analytic gradient; total_seconds includes initial seed",
            "backend_order": "alternated for dense and TBLite; occupied measured last",
        },
        "hardware": platform.platform(),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
