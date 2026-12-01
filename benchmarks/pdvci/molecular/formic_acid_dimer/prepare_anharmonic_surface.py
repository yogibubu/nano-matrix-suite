"""Prepare a reduced transverse anharmonic sampling plan for LOCK."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_rovib import isotopic_masses_amu
from matrix_smith import CurvilinearTunnelingPath, reconstruct_curvilinear_isotopologue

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
    parser.add_argument("--active-mode-count", type=int, default=2)
    parser.add_argument(
        "--dimensionless-grid", type=float, nargs="+",
        default=(-2.0, -1.0, 0.0, 1.0, 2.0),
    )
    args = parser.parse_args()
    if args.active_mode_count < 1:
        raise ValueError("active-mode-count must be positive")
    grid = np.asarray(args.dimensionless_grid, dtype=float)
    if (grid.ndim != 1 or len(grid) < 3 or len(np.unique(grid)) != len(grid)
            or not np.all(np.isfinite(grid)) or not np.any(grid == 0.0)):
        raise ValueError("dimensionless grid must contain distinct finite values and zero")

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
    selected = np.asarray(screen["sensitivity_order_one_based"], dtype=int) - 1
    selected = selected[:args.active_mode_count]
    if np.any(selected < 0) or np.any(selected >= frequencies.shape[1]):
        raise ValueError("mode screen contains an invalid transverse-mode index")

    left = 0
    right = len(path.coordinates) - 1
    sqrt_mass = np.repeat(np.sqrt(masses), 3)
    left_directions = frames[left][:, selected] / sqrt_mass[:, None]
    right_directions = frames[right][:, selected] / sqrt_mass[:, None]
    transformed = action @ right_directions
    normalized_left = left_directions / np.linalg.norm(left_directions, axis=0)
    normalized_right = transformed / np.linalg.norm(transformed, axis=0)
    overlap = normalized_left.T @ normalized_right
    symmetry = np.zeros_like(overlap, dtype=int)
    rows, columns = linear_sum_assignment(-np.abs(overlap))
    for row, column in zip(rows, columns, strict=True):
        if abs(overlap[row, column]) < 1.0 - 1.0e-8:
            raise RuntimeError("selected modes are not closed under path symmetry")
        symmetry[row, column] = 1 if overlap[row, column] > 0.0 else -1

    samples = []
    for path_index, geometry in enumerate(path.geometries_angstrom):
        local_frequency = frequencies[path_index, selected]
        oscillator_scale = np.sqrt(2.0 * KINETIC_CM / local_frequency)
        cartesian_directions = frames[path_index][:, selected] / sqrt_mass[:, None]
        for coordinates in product(grid, repeat=len(selected)):
            dimensionless = np.asarray(coordinates, dtype=float)
            displacement = cartesian_directions @ (oscillator_scale * dimensionless)
            samples.append({
                "path_index": path_index,
                "path_coordinate_sqrt_amu_angstrom": float(path.coordinates[path_index]),
                "dimensionless_transverse_coordinates": dimensionless.tolist(),
                "geometry_angstrom": (
                    np.asarray(geometry) + displacement.reshape(-1, 3)
                ).tolist(),
            })
    result = {
        "schema": "matrix.lock.reduced_anharmonic_sampling.v1",
        "isotopologue_coordinate_system": "DCOOH-HCOOH",
        "symbols": list(symbols),
        "masses_amu": masses.tolist(),
        "selected_transverse_modes_one_based": (selected + 1).tolist(),
        "selection": "single-mode LOCK splitting sensitivity",
        "coordinate_symmetry": symmetry.tolist(),
        "dimensionless_grid": grid.tolist(),
        "path_coordinates_sqrt_amu_angstrom": list(path.coordinates),
        "frequencies_cm-1": frequencies[:, selected].tolist(),
        "oscillator_scales_sqrt_amu_angstrom": np.sqrt(
            2.0 * KINETIC_CM / frequencies[:, selected]
        ).tolist(),
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "selected_transverse_modes_one_based": (selected + 1).tolist(),
        "path_points": len(path.coordinates),
        "samples": len(samples),
    }, indent=2))


if __name__ == "__main__":
    main()
