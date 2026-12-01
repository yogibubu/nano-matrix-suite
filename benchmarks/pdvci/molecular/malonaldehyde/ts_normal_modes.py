"""Mass-weighted rectilinear normal coordinates of the transfer saddle.

The six rigid-body directions are removed before diagonalizing the Cartesian
Hessian. Q[0] is the unique imaginary mode; Q[1:] are the 20 real modes.
Coordinates have units sqrt(amu) angstrom and the kinetic matrix is the identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from matrix_gaussian.fchk import lower_to_symmetric, read_gaussian_fchk


ANGSTROM_PER_BOHR = 0.529177210903


@dataclass(frozen=True)
class TSNormalModes:
    reference_angstrom: np.ndarray
    masses_amu: np.ndarray
    vectors: np.ndarray
    force_eigenvalues: np.ndarray

    @classmethod
    def from_fchk(cls, path: Path) -> "TSNormalModes":
        data = read_gaussian_fchk(path)
        atom_masses = data.masses_amu
        mass = np.repeat(atom_masses, 3)
        reference = data.cartesian_coordinates_bohr * ANGSTROM_PER_BOHR
        reference -= np.average(reference, axis=0, weights=atom_masses)
        sqrt_mass = np.sqrt(mass)
        tangent = []
        for axis in np.eye(3):
            tangent.append(np.tile(axis, (len(atom_masses), 1)).reshape(-1) * sqrt_mass)
            tangent.append(np.cross(np.tile(axis, (len(atom_masses), 1)), reference).reshape(-1) * sqrt_mass)
        internal = null_space(np.stack(tangent, axis=1).T)
        if internal.shape != (mass.size, mass.size - 6):
            raise ValueError("saddle has no six-dimensional rigid-body space")
        hessian = lower_to_symmetric(data.cartesian_hessian_lower)
        mass_hessian = hessian / sqrt_mass[:, None] / sqrt_mass[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(internal.T @ mass_hessian @ internal)
        if eigenvalues[0] >= 0 or np.any(eigenvalues[1:] <= 0):
            raise ValueError("saddle must have exactly one imaginary vibration")
        vectors = internal @ eigenvectors
        displacement = (vectors[:, 0] / sqrt_mass).reshape(-1, 3)
        radial_1 = (reference[6] - reference[7]) / np.linalg.norm(reference[6] - reference[7])
        radial_2 = (reference[6] - reference[8]) / np.linalg.norm(reference[6] - reference[8])
        dq_dqim = (radial_2 @ (displacement[6] - displacement[8])
                   - radial_1 @ (displacement[6] - displacement[7])) / 2
        if dq_dqim < 0:
            vectors[:, 0] *= -1
        if abs(np.dot(vectors[:, 0], vectors[:, 0]) - 1.0) > 1e-10:
            raise ValueError("normal-mode basis is not normalized")
        return cls(reference, atom_masses, vectors, eigenvalues)

    def cartesian(self, coordinates: np.ndarray) -> np.ndarray:
        if coordinates.shape != (self.vectors.shape[1],):
            raise ValueError("wrong number of TS normal coordinates")
        mass = np.repeat(self.masses_amu, 3)
        displacement = (self.vectors @ coordinates / np.sqrt(mass)).reshape(-1, 3)
        return self.reference_angstrom + displacement

    def aligned(self, coordinates_angstrom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return Eckart-aligned geometry and its rotation into the TS frame."""
        centered = coordinates_angstrom - np.average(coordinates_angstrom, axis=0,
                                                       weights=self.masses_amu)
        left, _, right = np.linalg.svd((centered * self.masses_amu[:, None]).T
                                        @ self.reference_angstrom)
        rotation = left @ np.diag((1.0, 1.0, np.linalg.det(left @ right))) @ right
        return centered @ rotation, rotation

    def project(self, coordinates_angstrom: np.ndarray) -> np.ndarray:
        aligned, _ = self.aligned(coordinates_angstrom)
        mass = np.repeat(self.masses_amu, 3)
        return self.vectors.T @ ((aligned - self.reference_angstrom).reshape(-1)
                                 * np.sqrt(mass))

    def mode_gradient(self, cartesian_gradient_hartree_per_bohr: np.ndarray,
                      rotation_to_ts: np.ndarray) -> np.ndarray:
        gradient = cartesian_gradient_hartree_per_bohr.reshape(-1, 3) @ rotation_to_ts
        mass = np.repeat(self.masses_amu, 3)
        return self.vectors.T @ (gradient.reshape(-1) / np.sqrt(mass)) / ANGSTROM_PER_BOHR
