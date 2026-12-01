#!/usr/bin/env python3
"""Static GFN2 energy/gradient audit of a nonorthogonal local occupied factor.

This is an opt-in representation test at one geometry, not a target-geometry
SCF benchmark. The inverse occupied metric is dense and included explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.localized_molecular_orbitals import localize_molecular_orbitals
from matrix_gfn2.occupied_analytic_gradient import prepare_occupied_analytic_gradient
from matrix_gfn2.occupied_local_subspace import MetricOccupiedSubspace, OccupiedSubspace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    geometry = Path(__file__).with_name("occupied_subspace_glycine8_geometry_20261001.json")
    source = json.loads(geometry.read_text(encoding="utf-8"))
    symbols = tuple(source["symbols"])
    xyz = np.asarray(source["coordinates_angstrom"], dtype=float)

    # Both numerical runtimes must be visible when the one-thread cap is set.
    import matrix_gfn2.interface  # noqa: F401
    import tblite.interface  # noqa: F401
    with threadpool_limits(1):
        pools = threadpool_info()
        if any(item["num_threads"] != 1 for item in pools):
            raise RuntimeError("a numerical pool escaped the one-thread limit")
        started = perf_counter()
        initial = GFN2Calculator(symbols, scf_convergence_mode="tblite")
        solved = initial.evaluate(
            xyz, compute_bond_orders=False, collect_telemetry=False,
            retain_orbitals=True,
        )
        dense_seconds = perf_counter() - started
        state = solved.orbital_state
        if not solved.converged or state is None:
            raise RuntimeError("dense reference did not converge")
        occupations = state.alpha_occupations + state.beta_occupations
        occupied = int(np.count_nonzero(occupations > 1.0))
        started = perf_counter()
        localized = localize_molecular_orbitals(
            state.coefficients, state.overlap, state.ao_atom, occupations,
            maximum_sweeps=8, population_scheme="cholesky",
        )
        localization_seconds = perf_counter() - started
        worker = GFN2Calculator(symbols, scf_convergence_mode="tblite")
        overlap, fock_and_energy, analytic_gradient = (
            prepare_occupied_analytic_gradient(worker, xyz)
        )
        full = OccupiedSubspace.from_dense(
            localized.coefficients[:, :occupied], state.ao_atom,
        )
        reference_energy, reference_gradient = analytic_gradient(full)
        reference_fock, _ = fock_and_energy(full.density())
        reference_c = full.coefficients.toarray()
        reference_projected = reference_c.T @ reference_fock @ reference_c
        reference_stationarity = float(np.max(np.abs(
            reference_fock @ reference_c
            - overlap @ reference_c @ reference_projected
        )))
        records = []
        for threshold in (1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12):
            started = perf_counter()
            coefficients = localized.coefficients[:, :occupied].copy()
            atoms = state.ao_atom
            natoms = int(np.max(atoms)) + 1
            for column in range(occupied):
                population = np.bincount(
                    atoms, weights=coefficients[:, column] ** 2,
                    minlength=natoms,
                )
                keep = population >= threshold * float(np.sum(population))
                keep[int(np.argmax(population))] = True
                coefficients[~keep[atoms], column] = 0.0
            factor = MetricOccupiedSubspace.from_dense(
                coefficients, overlap, atoms,
            )
            preparation_seconds = perf_counter() - started
            started = perf_counter()
            energy, gradient = analytic_gradient(factor)
            gradient_seconds = perf_counter() - started
            fock, _ = fock_and_energy(factor.density())
            c = factor.coefficients.toarray()
            projected = c.T @ fock @ c
            stationarity = float(np.max(np.abs(
                fock @ c - overlap @ c @ (factor.inverse_metric @ projected)
            )))
            energy_error = float(energy - reference_energy)
            gradient_error = float(np.max(np.abs(gradient - reference_gradient)))
            records.append({
                "threshold": threshold,
                "coefficient_fill_fraction": factor.fill_fraction,
                "metric_condition_number": float(np.linalg.cond(factor.metric)),
                "metric_error": factor.metric_error(overlap),
                "energy_error_hartree": energy_error,
                "gradient_max_error_hartree_per_bohr": gradient_error,
                "stationarity_residual": stationarity,
                "stationarity_increase": stationarity - reference_stationarity,
                "passes_static_energy_gradient_gate": (
                    abs(energy_error) <= 1.0e-7
                    and gradient_error <= 1.0e-6
                    and factor.metric_error(overlap) <= 1.0e-8
                ),
                "preparation_seconds": preparation_seconds,
                "gradient_seconds": gradient_seconds,
            })
    output = {
        "schema": "fast_xtb.occupied_metric_locality_audit.v1",
        "geometry": str(geometry),
        "geometry_sha256": hashlib.sha256(geometry.read_bytes()).hexdigest(),
        "atoms": len(symbols),
        "aos": len(state.ao_atom),
        "occupied_orbitals": occupied,
        "effective_threadpools": pools,
        "scc_convergence": "tblite numerical targets",
        "dense_seed_seconds": dense_seconds,
        "localization_seconds": localization_seconds,
        "reference_energy_hartree": reference_energy,
        "reference_gradient_max_hartree_per_bohr": float(np.max(np.abs(
            reference_gradient
        ))),
        "reference_stationarity_residual": reference_stationarity,
        "records": records,
        "limitation": (
            "Static one-geometry representation audit. Full occupied metric inverse "
            "and GFN2 Fock/gradient remain dense; no sparse SCF or speedup claim."
        ),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
