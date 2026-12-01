"""Select the continuous conformer-II well and solve its adiabatic DVR."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.torsional_dvr import solve_confined_torsion_dvr

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES
from benchmarks.trinity_esalci_glycine_d3bj.torsion_dvr import _projected_tangent
from benchmarks.trinity_esalci_glycine_ii_d3bj.adiabatic_levels import (
    bath_zpe_at_point,
)


ROOT = Path(__file__).resolve().parent


def continuous_well(root: Path = ROOT) -> dict:
    """Keep the connected smooth scan segment that contains conformer II."""
    root = Path(root)
    points = []
    for index in range(64):
        name = (f"point_{index // 2:02d}" if index % 2 == 0 else
                f"point_{index:02d}_n64")
        points.append(json.loads((root / "torsion_relaxed" / f"{name}.json").read_text()))
    xyz = np.asarray([point["xyz_bohr"] for point in points])
    energy = np.asarray([point["energy_hartree"] for point in points])
    mass = np.asarray(MASSES)
    delta = xyz - np.roll(xyz, 1, axis=0)
    rms = np.sqrt(np.einsum("ijk,j,ijk->i", delta, mass, delta) / mass.sum())
    median = np.median(rms)
    mad = np.median(abs(rms - median))
    jumps = np.flatnonzero((rms > 3 * median) & (rms > median + 6 * mad))
    if len(jumps) < 2:
        raise ValueError("no independently delimited conformer-II well was found")
    preceding = int(jumps[jumps > 0][-1])
    following = int(jumps[jumps > 0][0])
    indices = np.r_[np.arange(preceding, 64), np.arange(following)]
    spacing = 2 * np.pi / 64
    unwrapped = np.where(indices >= preceding, indices - 64, indices)
    angles = unwrapped * spacing
    coordinates = xyz[indices]
    derivative = np.gradient(coordinates, spacing, axis=0, edge_order=2)
    inertia = np.asarray([np.dot(projected, projected) for projected in (
        _projected_tangent(coordinates[i], derivative[i])
        for i in range(len(indices))
    )])
    electronic = (energy[indices] - energy[0]) * CM_PER_HARTREE
    return {
        "indices": indices.tolist(),
        "angles_rad": angles.tolist(),
        "inertia_amu_bohr2": inertia.tolist(),
        "electronic_potential_cm": electronic.tolist(),
        "scan_jumps": jumps.tolist(),
        "max_adjacent_mass_weighted_rms_bohr": float(rms[indices[1:]].max()),
        "boundary_potential_cm": float(min(electronic[0], electronic[-1])),
    }


def solve(*, root: Path = ROOT, bath_zpe_cm: np.ndarray | None = None) -> dict:
    well = continuous_well(root)
    angle = np.asarray(well["angles_rad"])
    potential = np.asarray(well["electronic_potential_cm"])
    bath_reference = 0.0
    if bath_zpe_cm is not None:
        bath = np.asarray(bath_zpe_cm, dtype=float)
        if bath.shape != potential.shape:
            raise ValueError("bath ZPE must follow the selected well")
        bath_reference = float(bath[np.asarray(well["indices"]) == 0][0])
        potential = potential + bath - bath_reference
    inertia = np.asarray(well["inertia_amu_bohr2"])
    fine = solve_confined_torsion_dvr(
        angle, potential, inertia, grid_points=2048, level_count=40,
    )
    coarse = solve_confined_torsion_dvr(
        angle, potential, inertia, grid_points=1024, level_count=40,
    )
    energies = fine.energies_cm
    boundary = min(potential[0], potential[-1])
    bound_count = int(np.count_nonzero(energies < boundary))
    if bound_count < 2:
        raise ValueError("the conformer-II well does not support two bound levels")
    return {
        **well,
        "schema": "trinity.glycine_ii_confined_adiabatic_dvr.v1",
        "bath_included": bath_zpe_cm is not None,
        "bath_zpe_at_reference_cm": bath_reference,
        "adiabatic_zpe_cm": float(bath_reference + energies[0]),
        "adiabatic_potential_cm": potential.tolist(),
        "bound_level_count": bound_count,
        "bound_levels_relative_cm": (energies[:bound_count] - energies[0]).tolist(),
        "grid1024_minus_grid2048_first_gap_cm": float(
            (coarse.energies_cm[1] - coarse.energies_cm[0])
            - (energies[1] - energies[0])
        ),
    }


def adiabatic(*, root: Path = ROOT) -> dict:
    well = continuous_well(root)
    bath = np.asarray([
        bath_zpe_at_point(root, index=index, conformer="II")
        for index in well["indices"]
    ])
    result = solve(root=root, bath_zpe_cm=bath)
    (Path(root) / "torsion_dvr_adiabatic.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


if __name__ == "__main__":
    print(json.dumps(adiabatic(), indent=2))
