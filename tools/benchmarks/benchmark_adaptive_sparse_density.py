#!/usr/bin/env python3
"""Compare dense, existing sparse, and adaptive localized water routes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.adaptive_sparse_density import adaptive_sparse_density_scf
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("xyz", type=Path, nargs="?")
    parser.add_argument("--water-chain", type=int,
                        help="Number of translated water monomers in a linear chain")
    parser.add_argument("--domain-radius-bohr", type=float, default=20.0,
                        help="Initial localized AO pair radius (default: 20 bohr)")
    args = parser.parse_args()
    if os.environ.get("MATRIX_EXPERIMENTAL_AO_PAIR_CUTOFF_BOHR") != "20":
        raise ValueError(
            "set MATRIX_EXPERIMENTAL_AO_PAIR_CUTOFF_BOHR=20 for both routes"
        )
    if (args.xyz is None) == (args.water_chain is None):
        raise ValueError("supply exactly one of XYZ or --water-chain")
    if args.water_chain is not None:
        if not 7 <= args.water_chain <= 170:
            raise ValueError("water chain must contain 7--170 monomers")
        monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0),
                              (-0.24, 0.93, 0.0)))
        coordinates = np.vstack([
            monomer + np.asarray((3.0 * index, 0.0, 0.0))
            for index in range(args.water_chain)
        ])
        symbols = ("O", "H", "H") * args.water_chain
        count = len(symbols)
    else:
        lines = args.xyz.read_text(encoding="utf-8").splitlines()
        count = int(lines[0])
        records = [line.split() for line in lines[2:]]
        if len(records) != count:
            raise ValueError("XYZ atom count mismatch")
        symbols = tuple(record[0] for record in records)
        coordinates = np.asarray([
            [float(value) for value in record[1:4]] for record in records
        ])
    with threadpool_limits(limits=1):
        reference_calculator = GFN2Calculator(symbols)
        started = perf_counter()
        reference = reference_calculator.evaluate(
            coordinates, compute_bond_orders=False, collect_telemetry=False,
        )
        reference_seconds = perf_counter() - started
        baseline_calculator = GFN2Calculator(
            symbols, density_solver="sparse-sp2",
        )
        started = perf_counter()
        baseline = baseline_calculator._single_point_sparse(
            coordinates * ANGSTROM_TO_BOHR,
            compute_bond_orders=False,
        )
        baseline_seconds = perf_counter() - started
        started = perf_counter()
        adaptive = adaptive_sparse_density_scf(
            symbols, coordinates,
            reference_result=reference,
            domain_schedule=((args.domain_radius_bohr, 1), (20.0, 1))
            if args.domain_radius_bohr < 20.0 else ((20.0, 1),),
        )
        adaptive_seconds = perf_counter() - started
    result = adaptive.result
    print(json.dumps({
        "atoms": count,
        "orbitals": reference_calculator._basis_template.norbitals,
        "reference_seconds": reference_seconds,
        "existing_sparse_seconds": baseline_seconds,
        "adaptive_seconds_including_sparse_audits": adaptive_seconds,
        "existing_sparse_energy_difference_hartree": (
            baseline.energy_hartree - reference.energy_hartree
        ),
        "existing_sparse_maximum_gradient_difference_hartree_per_bohr": float(
            np.max(abs(
                baseline.gradient_hartree_per_bohr
                - reference.gradient_hartree_per_bohr
            ))
        ),
        "energy_difference_hartree": (
            result.energy_hartree - reference.energy_hartree
        ),
        "maximum_gradient_difference_hartree_per_bohr": float(np.max(abs(
            result.gradient_hartree_per_bohr
            - reference.gradient_hartree_per_bohr
        ))),
        "reference_iterations": reference.iterations,
        "existing_sparse_iterations": baseline.iterations,
        "sparse_iterations": result.iterations,
        "attempts": [attempt.__dict__ for attempt in adaptive.attempts],
    }))


if __name__ == "__main__":
    main()
