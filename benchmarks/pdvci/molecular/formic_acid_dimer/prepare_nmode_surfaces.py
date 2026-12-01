"""Prepare additional one-mode surfaces for an n-mode LOCK expansion."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_rovib import isotopic_masses_amu
from matrix_smith import CurvilinearTunnelingPath, reconstruct_curvilinear_isotopologue

from solve_nonadiabatic_channels import (
    KINETIC_CM,
    cartesian_action,
    read_operation,
    sampled_modes,
)


def mode_symmetry(
    frames: np.ndarray,
    action: np.ndarray,
    sqrt_mass: np.ndarray,
    mode: int,
) -> int:
    left = frames[0, :, mode] / sqrt_mass
    right = action @ (frames[-1, :, mode] / sqrt_mass)
    overlap = float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right)))
    if abs(overlap) < 1.0 - 1.0e-8:
        raise RuntimeError(f"transverse mode {mode + 1} is not closed under path symmetry")
    return 1 if overlap > 0.0 else -1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--hessians", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--symmetry-xyzin", type=Path, required=True)
    parser.add_argument("--mode-screen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-ranked-modes", type=int, default=2)
    parser.add_argument("--additional-mode-count", type=int, default=3)
    parser.add_argument(
        "--dimensionless-grid", type=float, nargs="+",
        default=(-1.5, -0.75, 0.0, 0.75, 1.5),
    )
    args = parser.parse_args()
    grid = np.asarray(args.dimensionless_grid, dtype=float)
    if (grid.ndim != 1 or len(grid) < 3 or len(np.unique(grid)) != len(grid)
            or not np.any(grid == 0.0)):
        raise ValueError("dimensionless grid must contain distinct values and zero")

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
    selected = ranked[
        args.skip_ranked_modes:
        args.skip_ranked_modes + args.additional_mode_count
    ]
    if len(selected) != args.additional_mode_count:
        raise ValueError("mode screen does not contain enough ranked modes")

    sqrt_mass = np.repeat(np.sqrt(masses), 3)
    components = []
    samples = []
    for component, mode in enumerate(selected):
        symmetry = mode_symmetry(frames, action, sqrt_mass, int(mode))
        components.append({
            "component": component,
            "transverse_mode_one_based": int(mode + 1),
            "coordinate_symmetry": [[symmetry]],
            "frequencies_cm-1": frequencies[:, mode].tolist(),
        })
        for path_index, geometry in enumerate(path.geometries_angstrom):
            frequency = frequencies[path_index, mode]
            scale = np.sqrt(2.0 * KINETIC_CM / frequency)
            direction = frames[path_index, :, mode] / sqrt_mass
            for (coordinate,) in product(grid, repeat=1):
                samples.append({
                    "component": component,
                    "path_index": path_index,
                    "path_coordinate_sqrt_amu_angstrom": float(
                        path.coordinates[path_index]
                    ),
                    "dimensionless_transverse_coordinates": [float(coordinate)],
                    "geometry_angstrom": (
                        np.asarray(geometry)
                        + (direction * scale * coordinate).reshape(-1, 3)
                    ).tolist(),
                })
    result = {
        "schema": "matrix.lock.nmode_sampling.v1",
        "isotopologue_coordinate_system": "DCOOH-HCOOH",
        "symbols": list(symbols),
        "masses_amu": masses.tolist(),
        "selection": "single-mode LOCK splitting sensitivity after explicit pair",
        "dimensionless_grid": grid.tolist(),
        "path_coordinates_sqrt_amu_angstrom": list(path.coordinates),
        "components": components,
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "selected_transverse_modes_one_based": (selected + 1).tolist(),
        "samples": len(samples),
    }, indent=2))


if __name__ == "__main__":
    main()
