"""Probe batched analytic ALPB geometry-Hessian actions on one geometry."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.alpb_hessian import _energy, _surface_neighbors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("xyz", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--directions", type=int, default=32)
    args = parser.parse_args()
    lines = args.xyz.read_text().splitlines()
    symbols = [line.split()[0] for line in lines[2:]]
    xyz = np.asarray([[float(value) for value in line.split()[1:4]]
                      for line in lines[2:]], dtype=float)
    if args.summary is not None:
        xyz = np.asarray(
            json.loads(args.summary.read_text())["final_coordinates_angstrom"],
            dtype=float,
        )
    calc = GFN2Calculator(symbols, alpb_solvent="methanol")
    result = calc.evaluate(
        xyz, retain_orbitals=True, compute_cm5=False, compute_bond_orders=False,
    )
    if result.orbital_state is None:
        raise RuntimeError("SCF state unavailable")
    context = calc.ground_state_hessian_operator(result.orbital_state).context
    charges = np.asarray(context["kernel"].reference_multipoles.charges)
    coordinates = np.asarray(context["coordinates"], dtype=float)
    numbers = np.asarray(calc.atomic_numbers)
    neighbors = _surface_neighbors(coordinates, numbers, calc.alpb_parameters)

    import torch

    torch.set_num_threads(1)
    point = torch.as_tensor(coordinates, dtype=torch.float64)
    qpoint = torch.as_tensor(charges, dtype=torch.float64)

    def geometry_gradient(positions):
        return torch.func.grad(
            lambda value: _energy(
                value, qpoint, numbers, calc.alpb_parameters, neighbors,
            ),
        )(positions)

    identity = torch.eye(point.numel(), dtype=point.dtype)
    directions = identity[:args.directions].reshape(-1, *point.shape)
    started = time.perf_counter()
    products = torch.vmap(
        lambda tangent: torch.func.jvp(
            geometry_gradient, (point,), (tangent,),
        )[1],
    )(directions)
    print(
        f"Batched E_RR: {len(directions)} directions in "
        f"{time.perf_counter() - started:.3f} s; "
        f"max abs {products.abs().max().item():.6g}",
        flush=True,
    )


if __name__ == "__main__":
    main()
