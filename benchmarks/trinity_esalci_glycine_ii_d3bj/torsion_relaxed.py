"""Full-period relaxed carboxyl torsion for glycine conformer II.

Unlike the planar conformer-I path, no reflection relation is imposed between
positive and negative angles.  The constrained optimizations are acquired on
ORACLE; subsequent DVR analysis uses only the saved electronic points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_gaussian import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr

from benchmarks.trinity_esalci_glycine_d3bj import torsion_relaxed as conformer_i
from benchmarks.trinity_esalci_glycine_d3bj.torsion_dvr import _projected_tangent


ROOT = Path(__file__).resolve().parent


def run(*, acquire: bool = False, grid_size: int = 32,
        max_index: int | None = None) -> dict:
    if grid_size not in (32, 64):
        raise ValueError("the glycine-II torsion supports 32 or 64 points")
    if max_index is None:
        max_index = grid_size - 1
    if not 0 <= max_index < grid_size:
        raise ValueError("max_index is outside the torsional grid")
    reference = read_gaussian_fchk(ROOT / "reference/reference.fchk")
    xyz0 = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    conformer_i.ROOT = ROOT
    records = [conformer_i._point(xyz0, index, grid_size, acquire=acquire)
               for index in range(max_index + 1)]
    if max_index < grid_size - 1:
        return {"completed_points": len(records), "grid_points": grid_size}

    xyz = np.asarray([point["xyz_bohr"] for point in records])
    energies = np.asarray([point["energy_hartree"] for point in records])
    dipoles = np.asarray([point["dipole_au"] for point in records])
    potential = (energies - energies.min()) * CM_PER_HARTREE
    wave_numbers = np.fft.fftfreq(grid_size, d=1.0 / grid_size)
    tangent = np.fft.ifft(
        (1j * wave_numbers)[:, None, None] * np.fft.fft(xyz, axis=0), axis=0,
    ).real
    inertia = np.asarray([np.dot(projected, projected) for projected in (
        _projected_tangent(xyz[index], tangent[index])
        for index in range(grid_size)
    )])
    dvr = solve_periodic_torsion_dvr(
        potential, inertia, dipole_au=dipoles, level_count=12,
    )
    result = {
        "schema": "trinity.glycine_ii_relaxed_torsion_dvr.v1",
        "method": "B3LYP-D3BJ/6-31G*",
        "backend": "G16.C02",
        "grid_points": grid_size,
        "mode": 1,
        "dihedral_atoms_1_based": [2, 1, 5, 8],
        "reflection_assumed": False,
        "angle_rad": (2 * np.pi * np.arange(grid_size) / grid_size).tolist(),
        "potential_cm": potential.tolist(),
        "inertia_amu_bohr2": inertia.tolist(),
        "potential_barrier_cm": float(potential.max()),
        "dvr_levels_relative_to_ground_cm": (
            dvr.energies_cm - dvr.energies_cm[0]
        ).tolist(),
        "dvr_ir_intensities_km_mol": dvr.ir_intensities_km_mol.tolist(),
    }
    name = ("torsion_dvr_relaxed.json" if grid_size == 64
            else "torsion_dvr_relaxed_n32.json")
    (ROOT / name).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    parser.add_argument("--grid-size", type=int, choices=(32, 64), default=32)
    parser.add_argument("--max-index", type=int)
    args = parser.parse_args()
    print(json.dumps(run(acquire=args.acquire, grid_size=args.grid_size,
                         max_index=args.max_index), indent=2))
