#!/usr/bin/env python3
"""Single-case algebra/gradient audit of sparse occupied reorthogonalization.

This is not a sparse end-to-end timing benchmark: the source eigensolve,
localization, target Fock, and analytic gradient remain dense.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csc_matrix
from threadpoolctl import threadpool_info, threadpool_limits

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.localized_molecular_orbitals import localize_molecular_orbitals
from matrix_gfn2.occupied_analytic_gradient import prepare_occupied_analytic_gradient
from matrix_gfn2.occupied_local_subspace import (
    MetricOccupiedSubspace, orthogonalize_local_occupied_subspace,
    relax_metric_occupied_subspace_lbfgs,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--residues", type=int, choices=(32, 64), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    xyz = Path(__file__).resolve().parents[2] / "tests/data" / (
        f"occupied_glycine{args.residues}_extended.xyz"
    )
    lines = xyz.read_text(encoding="utf-8").splitlines()[2:]
    symbols = tuple(line.split()[0] for line in lines)
    initial = np.asarray([
        [float(value) for value in line.split()[1:]] for line in lines
    ])
    target = initial.copy()
    target[3, 1] += 0.02
    import matrix_gfn2.interface  # noqa: F401
    import tblite.interface  # noqa: F401
    with threadpool_limits(1):
        pools = threadpool_info()
        if any(pool["num_threads"] != 1 for pool in pools):
            raise RuntimeError("a numerical pool escaped the one-thread limit")
        started = perf_counter()
        source = GFN2Calculator(symbols, scf_convergence_mode="tblite").evaluate(
            initial, compute_bond_orders=False, collect_telemetry=False,
            retain_orbitals=True,
        )
        if not source.converged or source.orbital_state is None:
            raise RuntimeError("source occupied state did not converge")
        state = source.orbital_state
        occupations = state.alpha_occupations + state.beta_occupations
        if not np.all((occupations < 1.0e-9) | (abs(occupations - 2.0) < 1.0e-9)):
            raise RuntimeError("the occupied factor requires integer occupations")
        occupied = int(np.count_nonzero(occupations > 1.0))
        localized = localize_molecular_orbitals(
            state.coefficients, state.overlap, state.ao_atom, occupations,
            maximum_sweeps=8, population_scheme="cholesky", backend="numba",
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

        overlap, fock_and_energy, analytic_gradient = (
            prepare_occupied_analytic_gradient(
                GFN2Calculator(symbols, scf_convergence_mode="tblite"), target,
            )
        )
        current = MetricOccupiedSubspace.from_dense(
            coefficients, overlap, atoms,
        )
        started = perf_counter()
        for threshold, radius in (
            (1.0e-10, 5.0), (1.0e-12, 5.0), (1.0e-14, 5.0),
            (1.0e-16, 5.0), (1.0e-16, 7.5), (1.0e-16, 10.0),
        ):
            relaxed = relax_metric_occupied_subspace_lbfgs(
                current, overlap, target, fock_and_energy,
                radius_angstrom=radius, support_threshold=threshold,
                maximum_cycles=100, residual_tolerance=1.5e-6,
            )
            current = relaxed.subspace
            if relaxed.converged:
                break
        if not relaxed.converged:
            raise RuntimeError("metric occupied relaxation did not converge")
        relaxation_seconds = perf_counter() - started
        started = perf_counter()
        corrected = orthogonalize_local_occupied_subspace(
            current.coefficients, csc_matrix(overlap), atoms,
            truncation_threshold=1.0e-10,
        )
        correction_seconds = perf_counter() - started
        metric_energy, metric_gradient = analytic_gradient(current)
        corrected_energy, corrected_gradient = analytic_gradient(
            corrected.subspace,
        )
        strict = GFN2Calculator(
            symbols, scf_convergence_mode="tblite",
            scf_energy_tolerance_hartree=1.0e-9,
            scf_mixer_tolerance=1.0e-7,
        ).evaluate(target, compute_bond_orders=False, collect_telemetry=False)
    record = {
        "schema": "fast_xtb.occupied_local_orthogonality_audit.v1",
        "geometry": str(xyz),
        "residues": args.residues,
        "atoms": len(symbols),
        "aos": len(atoms),
        "occupied_orbitals": occupied,
        "effective_threadpools": pools,
        "source_seconds": source_seconds,
        "metric_relaxation_seconds": relaxation_seconds,
        "local_orthogonalization_seconds": correction_seconds,
        "metric_factor_fill": current.fill_fraction,
        "metric_factor_orthogonality_error": float(np.max(abs(
            current.metric - np.eye(occupied)
        ))),
        "metric_correction_fill": corrected.metric_fill_fraction,
        "orthogonal_factor_fill": corrected.subspace.fill_fraction,
        "polynomial_order": corrected.polynomial_order,
        "orthogonality_error": corrected.maximum_orthogonality_error,
        "energy_difference_from_exact_metric_hartree": (
            corrected_energy - metric_energy
        ),
        "gradient_max_difference_from_exact_metric_hartree_per_bohr": float(
            np.max(abs(corrected_gradient - metric_gradient))
        ),
        "energy_error_from_strict_dense_hartree": (
            corrected_energy - strict.energy_hartree
        ),
        "gradient_max_error_from_strict_dense_hartree_per_bohr": float(
            np.max(abs(corrected_gradient - strict.gradient_hartree_per_bohr))
        ),
        "limitation": (
            "Initial eigensolve/localization and target Fock/gradient are dense. "
            "This is an algebraic locality pilot, not a linear-scaling result."
        ),
    }
    record["passes_error_budget"] = bool(
        abs(record["energy_error_from_strict_dense_hartree"]) <= 1.0e-7
        and record["gradient_max_error_from_strict_dense_hartree_per_bohr"]
        <= 1.0e-6
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
