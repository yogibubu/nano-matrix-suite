"""Prepare sparse two-mode increments for a LOCK n-mode expansion."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_rovib import isotopic_masses_amu
from matrix_smith import CurvilinearTunnelingPath, reconstruct_curvilinear_isotopologue

from prepare_nmode_surfaces import mode_symmetry
from solve_nonadiabatic_channels import (
    KINETIC_CM,
    cartesian_action,
    read_operation,
    sampled_modes,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--hessians", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--symmetry-xyzin", type=Path, required=True)
    parser.add_argument("--mode-screen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--rank-pairs", nargs="+", default=("0:2", "0:3", "0:4"),
        help="zero-based sensitivity-rank pairs, for example 0:2 1:3",
    )
    parser.add_argument(
        "--dimensionless-grid", type=float, nargs="+",
        default=(-1.5, -0.75, 0.0, 0.75, 1.5),
    )
    args = parser.parse_args()
    grid = np.asarray(args.dimensionless_grid, dtype=float)
    if (grid.ndim != 1 or len(grid) < 3 or len(np.unique(grid)) != len(grid)
            or not np.any(grid == 0.0)):
        raise ValueError("dimensionless grid must contain distinct values and zero")
    nonzero = grid[~np.isclose(grid, 0.0, atol=1.0e-12)]

    raw = json.loads(args.path.read_text(encoding="utf-8"))
    parent = CurvilinearTunnelingPath.from_dict(raw["path"])
    reference = read_gaussian_fchk(args.reference)
    symbols = tuple(
        {1: "H", 6: "C", 8: "O"}[int(value)] for value in reference.atomic_numbers
    )
    substitutions = {2: 2}
    masses = isotopic_masses_amu(symbols, substitutions)
    path = reconstruct_curvilinear_isotopologue(
        parent, masses, label="DCOOH-HCOOH", substitutions=substitutions,
    )
    permutation, rotation = read_operation(
        args.symmetry_xyzin, "C2x^1", len(symbols),
    )
    action = cartesian_action(permutation, rotation)
    with np.load(args.hessians) as archive:
        frequencies, frames = sampled_modes(path, archive, masses, action)
    screen = json.loads(args.mode_screen.read_text(encoding="utf-8"))
    ranked = np.asarray(screen["sensitivity_order_one_based"], dtype=int) - 1
    rank_pairs = []
    for value in args.rank_pairs:
        fields = value.split(":")
        if len(fields) != 2:
            raise ValueError("rank pairs must use FIRST:SECOND syntax")
        rank_pairs.append(tuple(int(field) for field in fields))
    canonical_pairs = [tuple(sorted(pair)) for pair in rank_pairs]
    requested_ranks = [rank for pair in canonical_pairs for rank in pair]
    if (not requested_ranks or min(requested_ranks) < 0
            or max(requested_ranks) >= len(ranked)
            or len(set(canonical_pairs)) != len(canonical_pairs)
            or any(first == second for first, second in canonical_pairs)):
        raise ValueError("pair ranks are invalid for the mode screen")
    mode_pairs = [tuple(int(ranked[index]) for index in pair)
                  for pair in canonical_pairs]

    sqrt_mass = np.repeat(np.sqrt(masses), 3)
    components, samples = [], []
    for component, modes in enumerate(mode_pairs):
        parities = [
            mode_symmetry(frames, action, sqrt_mass, mode) for mode in modes
        ]
        components.append({
            "component": component,
            "active_transverse_modes_one_based": [mode + 1 for mode in modes],
            "coordinate_symmetry": np.diag(parities).tolist(),
            "frequencies_cm-1": frequencies[:, modes].tolist(),
        })
        for path_index, geometry in enumerate(path.geometries_angstrom):
            directions = [frames[path_index, :, mode] / sqrt_mass for mode in modes]
            scales = [
                np.sqrt(2.0 * KINETIC_CM / frequencies[path_index, mode])
                for mode in modes
            ]
            for coordinates in product(nonzero, repeat=2):
                displacement = sum(
                    direction * scale * coordinate
                    for direction, scale, coordinate in zip(
                        directions, scales, coordinates, strict=True,
                    )
                )
                samples.append({
                    "component": component,
                    "path_index": path_index,
                    "path_coordinate_sqrt_amu_angstrom": float(
                        path.coordinates[path_index]
                    ),
                    "dimensionless_transverse_coordinates": [
                        float(value) for value in coordinates
                    ],
                    "geometry_angstrom": (
                        np.asarray(geometry) + displacement.reshape(-1, 3)
                    ).tolist(),
                })
    result = {
        "schema": "matrix.lock.nmode_interaction_sampling.v1",
        "isotopologue_coordinate_system": "DCOOH-HCOOH",
        "symbols": list(symbols),
        "masses_amu": masses.tolist(),
        "selection": "ranked LOCK splitting sensitivity pair increments",
        "dimensionless_grid": grid.tolist(),
        "path_coordinates_sqrt_amu_angstrom": list(path.coordinates),
        "components": components,
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "pairs_one_based": [item["active_transverse_modes_one_based"]
                            for item in components],
        "new_electronic_structure_points": len(samples),
    }, indent=2))


if __name__ == "__main__":
    main()
