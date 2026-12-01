"""Constrained B3LYP-D3BJ carboxyl torsion scan and one-dimensional DVR.

The O(2)-C(1)-C(5)-N(8) dihedral is fixed; all remaining internal degrees
of freedom relax. Electronic acquisition is restricted to ORACLE.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import _read_fchk_blocks, lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.torsional_dvr import (
    solve_periodic_torsion_dvr,
)

from benchmarks.trinity_esalci_formic_d3bj.compare import align_eckart
from benchmarks.trinity_esalci_glycine_d3bj.compare import ATOMS, MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_dvr import (
    _cubic_coupling_norm, _projected_tangent, cubic_fermi_coupling_norm,
    rotated_geometry,
)


DEFAULT_GRID_SIZE = 64
ROUTE = ("#p B3LYP/6-31G(d) EmpiricalDispersion=GD3BJ "
         "Opt=(ModRedundant,MaxCycles=150) Int=UltraFine output=pickett")


def _dihedral(xyz: np.ndarray, atoms: tuple[int, int, int, int]) -> float:
    p = np.asarray(xyz)[np.array(atoms) - 1]
    b0, b1, b2 = -(p[1] - p[0]), p[2] - p[1], p[3] - p[2]
    b1 /= np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return float(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def _rotor_mode_overlaps(xyz: np.ndarray, modes: np.ndarray,
                         axis_atoms: tuple[int, int], rotating_atoms: tuple[int, ...]
                         ) -> np.ndarray:
    first, second = (atom - 1 for atom in axis_atoms)
    axis = xyz[second] - xyz[first]
    axis /= np.linalg.norm(axis)
    tangent = np.zeros_like(xyz)
    for atom in rotating_atoms:
        tangent[atom - 1] = np.cross(axis, xyz[atom - 1] - xyz[first])
    weighted = _projected_tangent(xyz, tangent)
    modes_weighted = modes * np.repeat(np.sqrt(MASSES), 3)[:, None]
    return abs(modes_weighted.T @ weighted) / np.linalg.norm(weighted)


def _point(reference_bohr: np.ndarray, index: int, grid_size: int,
           *, acquire: bool) -> dict:
    if grid_size == 32:
        path = ROOT / "torsion_relaxed" / f"point_{index:02d}.json"
    elif grid_size == 64 and index % 2 == 0:
        path = ROOT / "torsion_relaxed" / f"point_{index // 2:02d}.json"
    else:
        path = ROOT / "torsion_relaxed" / f"point_{index:02d}_n{grid_size}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("dipole_frame") == "reference_eckart":
            return saved
    if index == 0:
        data = read_gaussian_fchk(ROOT / "reference/reference.fchk")
        record = {"angle_rad": 0.0, "energy_hartree": float(data.total_energy_hartree),
                  "xyz_bohr": reference_bohr.tolist(),
                  "dipole_au": np.asarray(data.dipole_moment_au).tolist(),
                  "dipole_frame": "reference_eckart"}
    else:
        if not acquire and not path.exists():
            raise FileNotFoundError(f"relaxed torsion point {index} missing: {path}")
        if acquire and "oracle" not in socket.gethostname().lower():
            raise RuntimeError("glycine torsion QM acquisition is restricted to ORACLE")
        angle = 2 * np.pi * index / grid_size
        initial = rotated_geometry(reference_bohr, angle)
        work_size = 32 if grid_size == 64 and index % 2 == 0 else grid_size
        work_index = index // 2 if work_size == 32 and grid_size == 64 else index
        work_folder = "work" if work_size == 32 else f"work_n{work_size}"
        work = ROOT / "torsion_relaxed" / work_folder / f"{work_index:02d}"
        work.mkdir(parents=True, exist_ok=True)
        gjf = work / "point.gjf"
        if not (work / "point.fchk").exists():
            if not acquire:
                raise FileNotFoundError(f"relaxed torsion FCHK missing: {work}")
            gdv, formchk = shutil.which("gdv"), shutil.which("formchk")
            if not gdv or not formchk:
                raise RuntimeError("GDV and formchk must be available on ORACLE")
            lines = ["%chk=point.chk", "%nprocshared=8", "%mem=8GB", ROUTE,
                     "", f"Relaxed glycine torsion {index}/{grid_size}", "", "0 1"]
            lines.extend(f"{atom} {coord[0]:.12f} {coord[1]:.12f} {coord[2]:.12f}"
                         for atom, coord in zip(ATOMS, initial * BOHR_TO_ANGSTROM,
                                                strict=True))
            lines.extend(("", "D 2 1 5 8 F", "", ""))
            gjf.write_text("\n".join(lines))
            subprocess.run((gdv, "point.gjf"), cwd=work, check=True,
                           timeout=3600, stdout=subprocess.DEVNULL)
            log = (work / "point.log").read_text(errors="replace")
            if "Normal termination of Gaussian" not in log:
                raise RuntimeError(f"constrained optimization failed: {index}")
            subprocess.run((formchk, "point.chk", "point.fchk"), cwd=work,
                           check=True, timeout=60, stdout=subprocess.DEVNULL)
        blocks = _read_fchk_blocks(work / "point.fchk")
        if tuple(blocks["Atomic numbers"]) != (6, 8, 8, 1, 6, 1, 1, 7, 1, 1):
            raise ValueError("constrained optimization changed the atom order")
        observed = np.asarray(blocks["Current cartesian coordinates"]).reshape(10, 3)
        source, target = initial - initial.mean(axis=0), observed - observed.mean(axis=0)
        u, _, vt = np.linalg.svd(source.T @ target)
        rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
        oriented = (observed - observed.mean(axis=0)) @ rotation.T + initial.mean(axis=0)
        if abs(np.angle(np.exp(1j * (_dihedral(oriented, (2, 1, 5, 8))
                                   - _dihedral(initial, (2, 1, 5, 8)))))) > 1e-3:
            raise ValueError("optimization did not preserve the target dihedral")
        centered = oriented - np.average(oriented, axis=0, weights=MASSES)
        target = reference_bohr - np.average(reference_bohr, axis=0, weights=MASSES)
        eckart_u, _, eckart_vt = np.linalg.svd((centered * MASSES[:, None]).T @ target)
        eckart_rotation = eckart_u @ np.diag(
            (1.0, 1.0, np.linalg.det(eckart_u @ eckart_vt))
        ) @ eckart_vt
        aligned = centered @ eckart_rotation
        xyz = aligned + np.average(reference_bohr, axis=0, weights=MASSES)
        dipole = eckart_rotation.T @ rotation @ np.asarray(blocks["Dipole Moment"])
        record = {"angle_rad": angle, "energy_hartree": float(blocks["Total Energy"]),
                  "xyz_bohr": xyz.tolist(), "dipole_au": dipole.tolist(),
                  "dipole_frame": "reference_eckart"}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"relaxed torsion point {index}/{grid_size} complete", flush=True)
    return record


def run(*, acquire: bool = False, max_index: int | None = None,
        grid_size: int = DEFAULT_GRID_SIZE) -> dict:
    if grid_size not in (32, 64):
        raise ValueError("glycine relaxed torsion supports 32 or 64 grid points")
    if max_index is None:
        max_index = grid_size // 2
    reference = read_gaussian_fchk(ROOT / "reference/reference.fchk")
    xyz0 = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    records = [_point(xyz0, index, grid_size, acquire=acquire)
               for index in range(max_index + 1)]
    if max_index < grid_size // 2:
        return {"completed_points": max_index + 1,
                "energies_cm": [(p["energy_hartree"] - records[0]["energy_hartree"])
                                * CM_PER_HARTREE for p in records]}
    angles = 2 * np.pi * np.arange(grid_size) / grid_size
    xyz = np.empty((grid_size, 10, 3))
    energy = np.empty(grid_size)
    dipole = np.empty((grid_size, 3))
    reflection = np.array((1.0, 1.0, -1.0))
    for index, item in enumerate(records):
        xyz[index] = item["xyz_bohr"]
        energy[index] = item["energy_hartree"]
        dipole[index] = item["dipole_au"]
        if 0 < index < grid_size // 2:
            mirrored = np.asarray(item["xyz_bohr"]).copy() * reflection
            mirrored[[5, 6]] = mirrored[[6, 5]]
            mirrored[[8, 9]] = mirrored[[9, 8]]
            xyz[-index] = align_eckart(mirrored, xyz0, MASSES) + np.average(
                xyz0, axis=0, weights=MASSES)
            energy[-index] = energy[index]
            dipole[-index] = reflection * dipole[index]
    potential = (energy - min(energy)) * CM_PER_HARTREE
    wave_numbers = np.fft.fftfreq(grid_size, d=1.0 / grid_size)
    tangent = np.fft.ifft(
        (1j * wave_numbers)[:, None, None] * np.fft.fft(xyz, axis=0), axis=0,
    ).real
    inertia = np.array([np.dot(v, v) for v in (
        _projected_tangent(xyz[i], tangent[i]) for i in range(grid_size)
    )])
    dvr = solve_periodic_torsion_dvr(potential, inertia, dipole_au=dipole)
    coarse = solve_periodic_torsion_dvr(potential[::2], inertia[::2],
                                        dipole_au=dipole[::2])
    independent_mirror = ROOT / "torsion_relaxed" / "point_-4.json"
    mirror_checks = {}
    if independent_mirror.exists():
        negative = json.loads(independent_mirror.read_text())
        positive = records[grid_size // 8]
        mirror_checks = {
            "energy_residual_hartree": abs(
                negative["energy_hartree"] - positive["energy_hartree"]),
            "dipole_residual_au": float(np.max(abs(
                np.asarray(negative["dipole_au"])
                - np.asarray(positive["dipole_au"]) * reflection
            ))),
        }
    frequencies, modes = _eckart_projected_cartesian_modes(
        lower_to_symmetric(reference.cartesian_hessian_lower), xyz0, MASSES, 3)
    weighted_tangent = _projected_tangent(xyz[0], tangent[0])
    mass_mode = modes[:, 0] * np.repeat(np.sqrt(MASSES), 3)
    rotor_overlaps = {
        "carboxyl_cc": _rotor_mode_overlaps(xyz0, modes, (1, 5), (2, 3, 4)),
        "amino_cn": _rotor_mode_overlaps(xyz0, modes, (5, 8), (9, 10)),
        "hydroxyl_co": _rotor_mode_overlaps(xyz0, modes, (1, 3), (4,)),
    }
    selected = [int(index + 1) for index, overlap in
                enumerate(rotor_overlaps["carboxyl_cc"])
                if overlap > 0.95 and frequencies[index] < 150]
    report = {
        "schema": "trinity.glycine_relaxed_torsion_dvr.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02",
        "mode": 1, "dihedral_atoms_1_based": [2, 1, 5, 8],
        "grid_points": grid_size,
        "harmonic_mode_cm": float(frequencies[0]),
        "mass_weighted_path_overlap": float(abs(mass_mode @ weighted_tangent)
                                            / np.linalg.norm(weighted_tangent)),
        "torsional_mode_overlaps": {
            name: values[:7].tolist() for name, values in rotor_overlaps.items()
        },
        "selected_one_dimensional_dvr_modes": selected,
        "cubic_cross_mode_norm_cm": {
            "esalci": _cubic_coupling_norm("esalci"),
            "esalcc": _cubic_coupling_norm("esalcc"),
        },
        "cubic_fermi_cross_mode_norm_cm": {
            "esalci": cubic_fermi_coupling_norm("esalci"),
            "esalcc": cubic_fermi_coupling_norm("esalcc"),
        },
        "inertia_range_amu_bohr2": [float(min(inertia)), float(max(inertia))],
        "potential_barrier_cm": float(max(potential)),
        "coarse_to_fine_first_gap_difference_cm": float(abs(
            (dvr.energies_cm[1] - dvr.energies_cm[0])
            - (coarse.energies_cm[1] - coarse.energies_cm[0]))),
        "coarse_first_gap_cm": float(coarse.energies_cm[1] - coarse.energies_cm[0]),
        "coarse_first_ir_km_mol": float(coarse.ir_intensities_km_mol[1]),
        "coarse_to_fine_first_ir_difference_km_mol": float(abs(
            dvr.ir_intensities_km_mol[1] - coarse.ir_intensities_km_mol[1])),
        "independent_mirror_check": mirror_checks,
        "dvr_levels_relative_to_ground_cm": (dvr.energies_cm - dvr.energies_cm[0]).tolist(),
        "dvr_ir_intensities_km_mol": dvr.ir_intensities_km_mol.tolist(),
        "dvr_transition_dipoles_au": [[float(value.real), float(value.imag)]
                                      for value in dvr.transition_dipoles_au[1]],
        "angle_rad": angles.tolist(), "potential_cm": potential.tolist(),
        "inertia_amu_bohr2": inertia.tolist(),
    }
    (ROOT / "torsion_dvr_relaxed.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    parser.add_argument("--max-index", type=int)
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    options = parser.parse_args()
    print(json.dumps(run(acquire=options.acquire, max_index=options.max_index,
                         grid_size=options.grid_size), indent=2))
