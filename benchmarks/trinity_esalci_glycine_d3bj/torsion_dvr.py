"""Frozen-rotor diagnostic for glycine-I carboxyl rotation (mode 1).

Electronic single points are acquired only with --acquire on ORACLE. The
default path consumes saved points and never starts a QM calculation. The
relaxed torsional result used in the manuscript is in ``torsion_relaxed.py``.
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
    AMU_TO_ELECTRON_MASS, solve_periodic_torsion_dvr,
)

from benchmarks.trinity_esalci_formic_d3bj.compare import align_eckart
from benchmarks.trinity_esalci_glycine_d3bj.compare import ATOMS, MASSES, ROOT


DEFAULT_GRID_SIZE = 64
ROTATING_ATOMS = (1, 2, 3)  # zero-based: carbonyl O, hydroxyl O and OH H
ROUTE = "#p B3LYP/6-31G(d) EmpiricalDispersion=GD3BJ SP Int=UltraFine output=pickett"


def rotated_geometry(reference_bohr: np.ndarray, angle: float) -> np.ndarray:
    """Rotate the intact COOH fragment around the C(carboxyl)-C(alpha) bond."""
    xyz = np.asarray(reference_bohr, dtype=float).reshape(10, 3).copy()
    pivot = xyz[0]
    axis = xyz[4] - pivot
    axis /= np.linalg.norm(axis)
    cosine, sine = np.cos(angle), np.sin(angle)
    for atom in ROTATING_ATOMS:
        vector = xyz[atom] - pivot
        xyz[atom] = pivot + (cosine * vector + sine * np.cross(axis, vector)
                                   + (1 - cosine) * np.dot(axis, vector) * axis)
    return xyz


def _projected_tangent(xyz: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    center = np.average(xyz, axis=0, weights=MASSES)
    roots = np.sqrt(MASSES)[:, None]
    rigid = np.column_stack(
        [(roots * np.tile(unit, (10, 1))).ravel() for unit in np.eye(3)]
        + [(roots * np.cross(unit, xyz - center)).ravel() for unit in np.eye(3)]
    )
    rigid_basis, _ = np.linalg.qr(rigid)
    velocity = (roots * tangent).ravel()
    velocity -= rigid_basis @ (rigid_basis.T @ velocity)
    return velocity


def rigid_free_tangent(reference_bohr: np.ndarray, angle: float) -> np.ndarray:
    """Return the mass-weighted rigid-fragment tangent without rigid motions."""
    xyz = rotated_geometry(reference_bohr, angle)
    pivot = xyz[0]
    axis = xyz[4] - pivot
    axis /= np.linalg.norm(axis)
    tangent = np.zeros_like(xyz)
    for atom in ROTATING_ATOMS:
        tangent[atom] = np.cross(axis, xyz[atom] - pivot)
    return _projected_tangent(xyz, tangent)


def normal_tangent_geometry(reference_bohr: np.ndarray, angle: float,
                            modes: np.ndarray) -> np.ndarray:
    """Periodic rotor path whose equilibrium tangent is harmonic mode 1."""
    centered = align_eckart(rotated_geometry(reference_bohr, angle),
                            reference_bohr, MASSES)
    center = np.average(reference_bohr, axis=0, weights=MASSES)
    rotor_tangent = rigid_free_tangent(reference_bohr, 0.0)
    mass_mode = modes[:, 0] * np.repeat(np.sqrt(MASSES), 3)
    amplitude = mass_mode @ rotor_tangent
    correction = (amplitude * modes[:, 0]
                  - rotor_tangent / np.repeat(np.sqrt(MASSES), 3))
    return centered + center + np.sin(angle) * correction.reshape(10, 3)


def path_geometry(reference_bohr: np.ndarray, angle: float,
                  path: str, modes: np.ndarray) -> np.ndarray:
    return (normal_tangent_geometry(reference_bohr, angle, modes)
            if path == "normal_tangent" else rotated_geometry(reference_bohr, angle))


def effective_inertia(reference_bohr: np.ndarray, angle: float,
                      *, path: str = "frozen_rotor", modes: np.ndarray | None = None) -> float:
    """Return the path inertia after Eckart projection of rigid motions."""
    if path == "frozen_rotor":
        velocity = rigid_free_tangent(reference_bohr, angle)
    elif path == "normal_tangent" and modes is not None:
        step = 1e-5
        xyz = normal_tangent_geometry(reference_bohr, angle, modes)
        tangent = (normal_tangent_geometry(reference_bohr, angle + step, modes)
                   - normal_tangent_geometry(reference_bohr, angle - step, modes)) / (2 * step)
        velocity = _projected_tangent(xyz, tangent)
    else:
        raise ValueError("unknown torsion path")
    return float(np.dot(velocity, velocity))


def _point(reference_bohr: np.ndarray, grid_index: int, grid_size: int,
           *, path: str, modes: np.ndarray, acquire: bool) -> dict:
    prefix = "" if path == "frozen_rotor" else "normal_"
    if grid_size == 32:
        record_path = ROOT / "torsion_scan" / f"{prefix}point_{grid_index:02d}.json"
    elif grid_size == 64 and grid_index >= 0 and grid_index % 2 == 0:
        record_path = ROOT / "torsion_scan" / f"{prefix}point_{grid_index // 2:02d}.json"
    else:
        record_path = ROOT / "torsion_scan" / f"{prefix}point_{grid_index:+03d}_n{grid_size}.json"
    if record_path.exists():
        return json.loads(record_path.read_text())
    if not acquire:
        raise FileNotFoundError(f"torsion point {grid_index} missing: {record_path}")
    if "oracle" not in socket.gethostname().lower():
        raise RuntimeError("glycine torsion QM acquisition is restricted to ORACLE")
    gdv, formchk = shutil.which("gdv"), shutil.which("formchk")
    if gdv is None or formchk is None:
        raise RuntimeError("GDV and formchk must be available on ORACLE")
    angle = 2 * np.pi * grid_index / grid_size
    xyz_bohr = path_geometry(reference_bohr, angle, path, modes)
    xyz = xyz_bohr * BOHR_TO_ANGSTROM
    work = ROOT / "torsion_scan" / f"work_{path}_n{grid_size}" / f"{grid_index:+03d}"
    work.mkdir(parents=True, exist_ok=True)
    lines = ["%chk=point.chk", "%nprocshared=8", "%mem=8GB", ROUTE,
             "", f"Glycine carboxyl torsion {grid_index}/{grid_size}", "", "0 1"]
    lines.extend(f"{atom} {coord[0]:.12f} {coord[1]:.12f} {coord[2]:.12f}"
                 for atom, coord in zip(ATOMS, xyz, strict=True))
    if not (work / "point.fchk").exists():
        (work / "point.gjf").write_text("\n".join(lines) + "\n\n")
        subprocess.run((gdv, "point.gjf"), cwd=work, check=True, timeout=1200,
                       stdout=subprocess.DEVNULL)
        log = (work / "point.log").read_text(errors="replace")
        if "Normal termination of Gaussian" not in log:
            raise RuntimeError(f"torsion point did not terminate normally: {grid_index}")
        subprocess.run((formchk, "point.chk", "point.fchk"), cwd=work, check=True,
                       timeout=60, stdout=subprocess.DEVNULL)
    blocks = _read_fchk_blocks(work / "point.fchk")
    if tuple(blocks["Atomic numbers"]) != tuple((6, 8, 8, 1, 6, 1, 1, 7, 1, 1)):
        raise ValueError("torsion calculation changed the atom order")
    observed = np.asarray(blocks["Current cartesian coordinates"]).reshape(10, 3)
    source, target = xyz_bohr - xyz_bohr.mean(axis=0), observed - observed.mean(axis=0)
    u, _, vt = np.linalg.svd(source.T @ target)
    rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
    if np.max(abs(source @ rotation - target)) > 4e-7:
        raise ValueError("torsion point electronic orientation could not be mapped")
    dipole = rotation @ np.asarray(blocks["Dipole Moment"])
    record = {"angle_rad": angle, "energy_hartree": float(blocks["Total Energy"]),
              "dipole_au": dipole.tolist(), "route": ROUTE}
    record_path.parent.mkdir(exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"torsion point {grid_index}/{grid_size} complete", flush=True)
    return record


def _cubic_coupling_norm(chart: str, mode: int = 0) -> float:
    count = 24
    cubic = np.zeros((count, count, count))
    for index in range(count):
        path = ROOT / "mode_contributions" / chart / f"mode_{index:04d}.npz"
        with np.load(path, allow_pickle=False) as saved:
            indices = saved["f3_indices"]
            cubic[indices[:, 0], indices[:, 1], index] = saved["f3_values"]
    cubic = sum(np.transpose(cubic, axes) for axes in (
        (0, 1, 2), (0, 2, 1), (1, 0, 2),
        (1, 2, 0), (2, 0, 1), (2, 1, 0),
    )) / 6.0
    other = np.arange(count) != mode
    return float(np.linalg.norm(cubic[mode][np.ix_(other, other)]))


def cubic_fermi_coupling_norm(chart: str, mode: int = 0) -> float:
    """Norm of the complete Fermi cubic combination, including G prime."""
    count = 24
    cubic = np.zeros((count, count, count))
    metric_first = np.zeros_like(cubic)
    for index in range(count):
        path = ROOT / "mode_contributions" / chart / f"mode_{index:04d}.npz"
        with np.load(path, allow_pickle=False) as saved:
            for name, target in (("f3", cubic), ("g1", metric_first)):
                indices = saved[f"{name}_indices"]
                target[indices[:, 0], indices[:, 1], index] = saved[f"{name}_values"]
    cubic = sum(np.transpose(cubic, axes) for axes in (
        (0, 1, 2), (0, 2, 1), (1, 0, 2),
        (1, 2, 0), (2, 0, 1), (2, 1, 0),
    )) / 6.0
    rho = (cubic[:, :, mode] - metric_first[:, :, mode]
           + metric_first[:, mode, :] + metric_first[:, mode, :].T)
    other = np.arange(count) != mode
    return float(np.linalg.norm(rho[np.ix_(other, other)]))


def run(*, acquire: bool = False, grid_size: int = DEFAULT_GRID_SIZE,
        path: str = "frozen_rotor") -> dict:
    if grid_size not in (32, 64):
        raise ValueError("glycine torsion benchmark supports 32 or 64 grid points")
    if path not in ("frozen_rotor", "normal_tangent"):
        raise ValueError("unknown torsion path")
    reference = read_gaussian_fchk(ROOT / "reference/reference.fchk")
    xyz = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    frequencies, modes = _eckart_projected_cartesian_modes(
        lower_to_symmetric(reference.cartesian_hessian_lower), xyz, MASSES, 3,
    )
    angle = 2 * np.pi * np.arange(grid_size) / grid_size
    inertia = np.array([effective_inertia(xyz, a, path=path, modes=modes)
                        for a in angle])
    records = [_point(xyz, index, grid_size, path=path, modes=modes, acquire=acquire)
               for index in range(grid_size // 2 + 1)]
    mirror = _point(xyz, -grid_size // 8, grid_size,
                    path=path, modes=modes, acquire=acquire)
    energy = np.empty(grid_size)
    dipole = np.empty((grid_size, 3))
    reflection = np.array((1.0, 1.0, -1.0))
    for index, point in enumerate(records):
        energy[index] = point["energy_hartree"]
        dipole[index] = point["dipole_au"]
        if 0 < index < grid_size // 2:
            energy[-index] = energy[index]
            dipole[-index] = reflection * dipole[index]
    dipole[0, 2] = dipole[grid_size // 2, 2] = 0.0
    mirror_energy_residual = abs(
        mirror["energy_hartree"] - records[grid_size // 8]["energy_hartree"]
    )
    mirror_dipole_residual = float(np.max(abs(
        np.asarray(mirror["dipole_au"])
        - reflection * np.asarray(records[grid_size // 8]["dipole_au"])
    )))
    if mirror_energy_residual > 1e-6 or mirror_dipole_residual > 1e-4:
        raise ValueError("torsion reflection equivalence failed")
    potential = (energy - np.min(energy)) * CM_PER_HARTREE
    result = solve_periodic_torsion_dvr(potential, inertia, dipole_au=dipole)
    coarse = solve_periodic_torsion_dvr(potential[::2], inertia[::2],
                                        dipole_au=dipole[::2])
    weighted = rigid_free_tangent(xyz, 0.0)
    mode_mass_weighted = modes * np.repeat(np.sqrt(MASSES), 3)[:, None]
    overlap = abs(mode_mass_weighted[:, 0] @ weighted) / np.linalg.norm(weighted)
    local_curvature = 2 * (potential[1] - potential[0]) / angle[1]**2
    local_harmonic = np.sqrt(max(local_curvature, 0.0) * CM_PER_HARTREE /
                             (inertia[0] * AMU_TO_ELECTRON_MASS))
    report = {
        "schema": "trinity.glycine_torsion_dvr.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02",
        "path": path,
        "mode": 1, "rotating_fragment_atoms_1_based": [2, 3, 4],
        "axis_atoms_1_based": [1, 5], "grid_points": grid_size,
        "harmonic_mode_cm": float(frequencies[0]),
        "mass_weighted_rotor_overlap": float(overlap),
        "cubic_cross_mode_norm_cm": {
            "esalci": _cubic_coupling_norm("esalci"),
            "esalcc": _cubic_coupling_norm("esalcc"),
        },
        "cubic_fermi_cross_mode_norm_cm": {
            "esalci": cubic_fermi_coupling_norm("esalci"),
            "esalcc": cubic_fermi_coupling_norm("esalcc"),
        },
        "inertia_range_amu_bohr2": [float(np.min(inertia)), float(np.max(inertia))],
        "potential_barrier_cm": float(np.max(potential)),
        "potential_reference_cm": float(potential[0]),
        "local_harmonic_from_scan_cm": float(local_harmonic),
        "dvr_levels_relative_to_ground_cm": (result.energies_cm - result.energies_cm[0]).tolist(),
        "dvr_ir_intensities_km_mol": result.ir_intensities_km_mol.tolist(),
        "coarse_to_fine_first_gap_difference_cm": float(
            abs((result.energies_cm[1] - result.energies_cm[0])
                - (coarse.energies_cm[1] - coarse.energies_cm[0]))),
        "mirror_energy_residual_hartree": mirror_energy_residual,
        "mirror_dipole_residual_au": mirror_dipole_residual,
        "angle_rad": angle.tolist(), "potential_cm": potential.tolist(),
        "inertia_amu_bohr2": inertia.tolist(),
    }
    output = ROOT / ("torsion_dvr_normal.json" if path == "normal_tangent"
                     else "torsion_dvr.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true",
                        help="acquire missing energy-only points on ORACLE")
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--path", choices=("frozen_rotor", "normal_tangent"),
                        default="frozen_rotor")
    options = parser.parse_args()
    print(json.dumps(run(acquire=options.acquire, grid_size=options.grid_size,
                         path=options.path), indent=2))
