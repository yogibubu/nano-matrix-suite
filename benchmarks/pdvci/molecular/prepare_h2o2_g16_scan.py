"""Prepare and collect the full G16.C02 H2O2 torsion scan used by PDVCI.

Preparation writes only Gaussian inputs. Run the calculations on an appropriate
compute host, then collect their formatted checkpoints at full precision.
"""

import bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "tests/fixtures/trinity_h2o2_torsion_scan_g16.json"
DEFAULT_OUTPUT = ROOT / "tests/fixtures/pdvci_h2o2_torsion_scan_g16.npz"
ROUTE = "#p B3LYP/6-31G(d) Freq=NoRaman Int=UltraFine output=pickett"


def geometries():
    source = json.loads(SOURCE.read_text())
    reference = np.asarray(source["reference_geometry_angstrom"], dtype=float)
    axis = reference[1]-reference[0]
    axis /= np.linalg.norm(axis)
    vector = reference[3]-reference[1]
    angles = 2*np.pi*np.arange(24)/24
    xyz = []
    for phi in angles:
        delta = phi-source["reference_dihedral_rad"]
        rotated = (vector*np.cos(delta)
                   + np.cross(axis, vector)*np.sin(delta)
                   + axis*np.dot(axis, vector)*(1-np.cos(delta)))
        point = reference.copy()
        point[3] = point[1]+rotated
        xyz.append(point)
    return angles, np.asarray(xyz), source


def prepare(directory):
    angles, xyz, source = geometries()
    directory.mkdir(parents=True, exist_ok=True)
    for i, (phi, point) in enumerate(zip(angles, xyz)):
        folder = directory/f"{i:02d}"
        folder.mkdir(exist_ok=True)
        lines = ["%chk=point.chk", "%nprocshared=2", "%mem=2GB", ROUTE,
                 "", f"H2O2 torsion PDVCI phi={phi:.12f}", "", "0 1"]
        lines.extend(f"{atom} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}"
                     for atom, r in zip(("O", "O", "H", "H"), point))
        (folder/"point.gjf").write_text("\n".join(lines)+"\n\n")
    (directory/"metadata.json").write_text(json.dumps(dict(
        method=source["method"], route=ROUTE, angles_rad=angles.tolist(),
        reference_dihedral_rad=source["reference_dihedral_rad"],
        reference_geometry_angstrom=source["reference_geometry_angstrom"]),
        indent=2)+"\n")


def collect(directory, output):
    angles, xyz, source = geometries()
    energies, geometries_bohr, gradients, hessians, dipoles, jacobians = (
        [] for _ in range(6))
    for i, point in enumerate(xyz):
        data = read_gaussian_fchk(directory/f"{i:02d}"/"point.fchk")
        if tuple(data.atomic_numbers) != (8, 8, 1, 1):
            raise ValueError(f"G16 changed the atom order at point {i}")
        observed = np.asarray(data.cartesian_coordinates_bohr).reshape(4, 3)
        observed *= BOHR_TO_ANGSTROM
        left, _, right = np.linalg.svd(
            (point-point.mean(axis=0)).T @ (observed-observed.mean(axis=0)))
        rotation = left @ np.diag((1., 1., np.linalg.det(left @ right))) @ right
        if np.max(abs((point-point.mean(axis=0)) @ rotation
                      - (observed-observed.mean(axis=0)))) > 2e-7:
            raise ValueError(f"G16 point {i} cannot be aligned to its input")
        cartesian = np.kron(np.eye(4), rotation.T)
        hessian = cartesian.T @ lower_to_symmetric(
            data.cartesian_hessian_lower) @ cartesian
        jacobian = np.asarray(data.dipole_derivatives_au_per_bohr).reshape(12, 3).T
        energies.append(float(data.total_energy_hartree))
        geometries_bohr.append(point/BOHR_TO_ANGSTROM)
        gradients.append(cartesian.T @ data.cartesian_gradient_hartree_per_bohr)
        hessians.append(0.5*(hessian+hessian.T))
        dipoles.append(rotation @ data.dipole_moment_au)
        jacobians.append(rotation @ jacobian @ cartesian)
    if max(abs(np.asarray(energies[:13])-source["energies_hartree"])) > 1e-8:
        raise ValueError("full-cycle energies disagree with the saved G16 half-cycle")
    np.savez_compressed(output, angles_rad=angles,
        geometry_bohr=geometries_bohr, energy_hartree=energies,
        gradient_hartree_per_bohr=gradients,
        hessian_hartree_per_bohr2=hessians,
        dipole_au=dipoles, dipole_jacobian_au_per_bohr=jacobians)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "collect"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory)
    else:
        collect(args.directory, args.output)
