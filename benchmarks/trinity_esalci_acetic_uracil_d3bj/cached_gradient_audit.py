"""Read-only derivative diagnostics from the existing E/G/H point cache."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM, MolecularGeometry, analyze_molecular_symmetry
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.symmetry_stencil import SymmetryStencilEvaluator

from benchmarks.trinity_esalci_formic_d3bj.compare import ElectronicPoints
from benchmarks.trinity_esalci_acetic_uracil_d3bj.compare import ATOMS, MASSES, ROOT


def audit(name: str) -> dict:
    folder = ROOT / name
    data = read_gaussian_fchk(folder / "reference/reference.fchk")
    xyz = np.asarray(data.cartesian_coordinates_bohr).reshape(-1, 3)
    masses = np.array([MASSES[int(z)] for z in data.atomic_numbers])
    atoms = tuple(ATOMS[int(z)] for z in data.atomic_numbers)
    frequencies, cart_modes = _eckart_projected_cartesian_modes(
        lower_to_symmetric(data.cartesian_hessian_lower), xyz, masses, 3,
    )
    report = json.loads((folder / "comparison.json").read_text())
    modal = np.asarray(report["esalcc_acquisition"]["sonic_displacements_per_dimensionless_mode"])
    tangents = cart_modes @ modal
    steps = np.asarray(report["esalcc_acquisition"]["mode_steps_dimensionless"])
    backend = ElectronicPoints(folder, xyz, atoms, allow_new=False)

    def evaluate(position: np.ndarray) -> SimpleNamespace:
        point = backend.point(position)
        return SimpleNamespace(
            energy_hartree=point["energy"],
            gradient_hartree_per_bohr=point["gradient"],
            hessian_hartree_per_bohr2=point["hessian"],
            dipole_derivatives_au_per_bohr=point["dipole_jacobian"],
        )

    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=atoms, coordinates_angstrom=xyz * BOHR_TO_ANGSTROM),
        distance_tolerance=1e-8, inertia_tolerance=1e-8, max_rotation_order=6,
    )
    electronic = SymmetryStencilEvaluator(
        evaluate, xyz * BOHR_TO_ANGSTROM, masses, symmetry.operations,
        tolerance_angstrom=1e-8,
    )
    reference = electronic(xyz * BOHR_TO_ANGSTROM)
    g0 = np.asarray(reference.gradient_hartree_per_bohr).reshape(-1)
    e0 = float(reference.energy_hartree)
    cubic_from_gradients = np.zeros((len(frequencies), len(frequencies)))
    diagonal_quartic_from_gradients = np.zeros(len(frequencies))
    diagonal_quartic_from_energy_gradients = np.zeros(len(frequencies))
    diagonal_quartic_from_hessians = np.zeros(len(frequencies))
    for k, h in enumerate(steps):
        displacement = (h * tangents[:, k]).reshape(-1, 3)
        minus = electronic((xyz - displacement) * BOHR_TO_ANGSTROM)
        plus = electronic((xyz + displacement) * BOHR_TO_ANGSTROM)
        gm = CM_PER_HARTREE * tangents.T @ np.asarray(minus.gradient_hartree_per_bohr).reshape(-1)
        gp = CM_PER_HARTREE * tangents.T @ np.asarray(plus.gradient_hartree_per_bohr).reshape(-1)
        gr = CM_PER_HARTREE * tangents.T @ g0
        cubic_from_gradients[:, k] = (gp + gm - 2 * gr) / h**2
        f2 = CM_PER_HARTREE * tangents[:, k] @ (
            np.asarray(reference.hessian_hartree_per_bohr2) @ tangents[:, k]
        )
        gradient_slope = (gp[k] - gm[k]) / (2 * h)
        energy_curvature = CM_PER_HARTREE * (
            float(plus.energy_hartree) + float(minus.energy_hartree) - 2 * e0
        ) / h**2
        diagonal_quartic_from_gradients[k] = 6 * (gradient_slope - f2) / h**2
        diagonal_quartic_from_energy_gradients[k] = 12 * (
            gradient_slope - energy_curvature
        ) / h**2
        diagonal_quartic_from_hessians[k] = CM_PER_HARTREE * tangents[:, k] @ (
            (np.asarray(plus.hessian_hartree_per_bohr2)
             + np.asarray(minus.hessian_hartree_per_bohr2)
             - 2 * np.asarray(reference.hessian_hartree_per_bohr2)) @ tangents[:, k]
        ) / h**2
    return {
        "molecule": name,
        "new_electronic_points": backend.new,
        "frequencies_cm": frequencies.tolist(),
        "cubic_i_kk_from_gradients_cm": cubic_from_gradients.tolist(),
        "diagonal_quartic_from_gradients_cm": diagonal_quartic_from_gradients.tolist(),
        "diagonal_quartic_from_energy_gradients_cm": diagonal_quartic_from_energy_gradients.tolist(),
        "diagonal_quartic_from_hessians_cm": diagonal_quartic_from_hessians.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("acetic_acid", "uracil"))
    print(json.dumps(audit(parser.parse_args().name)))
