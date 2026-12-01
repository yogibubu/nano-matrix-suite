"""Time native ALPB Hessian setup and matrix-free actions for an XYZ geometry."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from matrix_gfn2 import GFN2Calculator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("xyz", type=Path)
    parser.add_argument("--summary", type=Path,
                        help="Use full-precision final coordinates from a LINK summary")
    parser.add_argument("--solvent", default="methanol")
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--indices", type=int, nargs="*")
    parser.add_argument("--full-workers", type=int)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.torch_threads is not None:
        import torch
        torch.set_num_threads(args.torch_threads)
    lines = args.xyz.read_text().splitlines()
    symbols = [line.split()[0] for line in lines[2:]]
    xyz = np.asarray([[float(v) for v in line.split()[1:4]] for line in lines[2:]])
    if len(symbols) != int(lines[0]):
        raise ValueError("XYZ atom count mismatch")
    if args.summary is not None:
        xyz = np.asarray(
            json.loads(args.summary.read_text())["final_coordinates_angstrom"],
            dtype=float,
        )
        if xyz.shape != (len(symbols), 3):
            raise ValueError("LINK summary geometry/XYZ mismatch")
    solvent = None if args.solvent.lower() == "none" else args.solvent
    calc = GFN2Calculator(symbols, alpb_solvent=solvent)
    if args.full_workers is not None:
        start = time.perf_counter()
        result, hessian = calc.evaluate_independent_hessian(
            xyz, workers=args.full_workers,
        )
        elapsed = time.perf_counter() - start
        print(
            f"Full Hessian: {elapsed:.3f} s; "
            f"energy {result.energy_hartree:.12f} Eh; "
            f"reciprocity {hessian.reciprocity_error_hartree_per_bohr2:.3e}",
            flush=True,
        )
        if args.output is not None:
            np.savez_compressed(
                args.output,
                hessian_au=hessian.hessian_hartree_per_bohr2,
                energy_hartree=result.energy_hartree,
                wall_seconds=elapsed,
            )
        return
    start = time.perf_counter()
    state = calc.evaluate(
        xyz, retain_orbitals=True, compute_cm5=False, compute_bond_orders=False,
    ).orbital_state
    print(f"SCF: {time.perf_counter() - start:.3f} s", flush=True)
    start = time.perf_counter()
    operator = calc.ground_state_hessian_operator(state)
    print(f"Hessian context: {time.perf_counter() - start:.3f} s", flush=True)
    if solvent is not None:
        start = time.perf_counter()
        calc._alpb_mixed_geometry_charge(operator.context)
        print(f"ALPB E_Rq: {time.perf_counter() - start:.3f} s", flush=True)
    columns = args.indices if args.indices is not None else range(args.columns)
    for column in columns:
        direction = np.zeros(operator.dimension)
        direction[column] = 1.0
        start = time.perf_counter()
        _, _, response = operator.directional_response(direction)
        response_seconds = time.perf_counter() - start
        start = time.perf_counter()
        calc.density_response_coordinate_vjp(
            state, response.density_derivative,
            response.weighted_density_derivative,
            _context=operator.context,
        )
        vjp_seconds = time.perf_counter() - start
        start = time.perf_counter()
        calc.ground_state_explicit_pair_hvp(
            state, direction.reshape(-1, 3), _context=operator.context,
        )
        explicit_seconds = time.perf_counter() - start
        print(
            f"Hessian column {column}: CPSCF {response_seconds:.3f} s, "
            f"VJP {vjp_seconds:.3f} s, explicit {explicit_seconds:.3f} s; "
            f"residual {response.residual_norm:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
