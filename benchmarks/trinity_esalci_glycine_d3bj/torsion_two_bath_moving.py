"""Cache-only glycine torsion with a periodic, moving two-mode bath block.

The pair of constrained modes 2/3 is transported as a subspace across its
two frequency-order crossings. Remaining modes enter as local harmonic ZPE.
No additional electronic-structure calculation is performed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_smith import build_gic_b_matrix
from matrix_trinity.torsional_bath import constrained_bath_frame, solve_torsion_two_bath
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import _torsion_definition
from benchmarks.trinity_esalci_glycine_d3bj.torsion_one_bath_constrained import (
    _rigid_free_metric, _scan_arrays,
)


def _rotation(angle: float) -> np.ndarray:
    return np.array([[np.cos(angle), -np.sin(angle)],
                     [np.sin(angle), np.cos(angle)]])


def periodic_transport(subspaces: np.ndarray) -> tuple[np.ndarray, dict]:
    """Transport an orientable rank-two block and remove its SO(2) holonomy."""
    raw = np.asarray(subspaces, dtype=float)
    if raw.ndim != 3 or raw.shape[2] != 2:
        raise ValueError("expected a sequence of two-column orthonormal frames")
    transported = raw.copy()
    overlaps = []
    for j in range(1, len(raw)):
        left, singular, right = np.linalg.svd(raw[j].T @ transported[j - 1])
        transported[j] = raw[j] @ left @ right
        overlaps.append(float(min(singular)))
    seam = transported[-1].T @ transported[0]
    left, singular, right = np.linalg.svd(seam)
    orthogonal = left @ right
    if np.linalg.det(orthogonal) < 0:
        raise ValueError("selected two-mode bath bundle is not orientable")
    angle = float(np.arctan2(orthogonal[1, 0], orthogonal[0, 0]))
    for j in range(len(raw)):
        transported[j] = transported[j] @ _rotation(angle * j / len(raw))
    closing = np.linalg.svd(transported[-1].T @ transported[0])[1]
    return transported, {
        "minimum_neighbor_subspace_overlap": min(overlaps + [float(min(closing))]),
        "holonomy_angle_rad": angle,
        "seam_frame_distance": float(np.linalg.norm(
            transported[-1].T @ transported[0] - np.eye(2))),
        "minimum_seam_subspace_overlap": float(min(singular)),
    }


def run(*, data_root: Path = ROOT, output: Path | None = None,
        grid_counts: tuple[int, ...] = (32, 64), occupation_count: int = 3,
        quadrature_count: int = 8) -> dict:
    xyz, gradients, hessians, dipoles, dipole_jacobians = _scan_arrays(Path(data_root))
    scan = json.loads((Path(data_root) / "torsion_dvr_relaxed.json").read_text())
    path_potential = np.asarray(scan["potential_cm"], dtype=float)
    mass_root = np.repeat(np.sqrt(MASSES), 3)
    inverse_mass_gradient = np.empty((64, 30))
    bprime = np.empty((64, 30, 30))
    stiffness = np.empty((64, 2, 2))
    residual_zpe = np.empty(64)
    full_zpe = np.empty(64)
    raw = np.empty((64, 30, 2))
    crossing_count = 0
    for j in range(64):
        definition = _torsion_definition(xyz[j] * BOHR_TO_ANGSTROM)
        b = np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[j] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM
        derivative = build_sparse_gic_b_matrix_derivative(
            definition, coordinates_angstrom=xyz[j] * BOHR_TO_ANGSTROM,
        )
        if derivative.numerical_fallback_primitives:
            raise ValueError("analytic SMITH B-prime is required")
        bprime[j] = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        inverse_mass_gradient[j] = b / mass_root**2
        frame = constrained_bath_frame(xyz[j], MASSES, b)
        lagrangian = (hessians[j]
                      - (gradients[j] @ b / (b @ b)) * bprime[j])
        cartesian = frame.basis / mass_root[:, None]
        eigenvalues, eigenvectors = np.linalg.eigh(cartesian.T @ lagrangian @ cartesian)
        if eigenvalues[0] <= 0:
            raise ValueError(f"unstable constrained bath at point {j}")
        raw[j] = frame.basis @ eigenvectors[:, 2:4]
        full_zpe[j] = 0.5 * np.sqrt(eigenvalues).sum() * HESSIAN_EIGENVALUE_TO_CM
        residual_zpe[j] = (0.5 * np.sqrt(np.delete(eigenvalues, [2, 3])).sum()
                           * HESSIAN_EIGENVALUE_TO_CM)
    for j in range(64):
        if abs(raw[j, :, 0] @ raw[(j + 1) % 64, :, 1]) > abs(
                raw[j, :, 0] @ raw[(j + 1) % 64, :, 0]):
            crossing_count += 1
    moving, gauge = periodic_transport(raw)
    second = np.empty((64, 30, 2, 2))
    dipole_prime = np.empty((64, 3, 2))
    zpe_error = []
    for j in range(64):
        u = moving[j] / mass_root[:, None]
        # A transported block remains invariant under the local Hessian.
        # Its off-diagonal force constant is retained after SO(2) rotation.
        definition = _torsion_definition(xyz[j] * BOHR_TO_ANGSTROM)
        b = np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[j] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM
        lagrangian = hessians[j] - (gradients[j] @ b / (b @ b)) * bprime[j]
        stiffness[j] = u.T @ lagrangian @ u
        values = np.linalg.eigvalsh(stiffness[j])
        zpe_error.append(abs(residual_zpe[j]
                             + 0.5 * np.sqrt(values).sum() * HESSIAN_EIGENVALUE_TO_CM
                             - full_zpe[j]))
        dipole_prime[j] = dipole_jacobians[j] @ u
        for a in range(2):
            for c in range(2):
                second[j, :, a, c] = (
                    -(u[:, a] @ bprime[j] @ u[:, c])
                    / (b @ inverse_mass_gradient[j]) * inverse_mass_gradient[j]
                    * mass_root)
    wave_numbers = np.fft.fftfreq(64, d=1 / 64)
    def angular_derivative(values: np.ndarray) -> np.ndarray:
        shape = (-1,) + (1,) * (values.ndim - 1)
        return np.fft.ifft((1j * wave_numbers).reshape(shape)
                           * np.fft.fft(values, axis=0), axis=0).real
    xyz_prime = angular_derivative(xyz)
    moving_prime = angular_derivative(moving)
    second_prime = angular_derivative(second)
    frequencies = np.sqrt(np.linalg.eigvalsh(stiffness[0])) * HESSIAN_EIGENVALUE_TO_CM
    nodes = np.polynomial.hermite.hermgauss(quadrature_count)[0]
    q = [nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
         for omega in frequencies]
    potential = np.empty((64, quadrature_count, quadrature_count))
    metric = np.empty((64, quadrature_count, quadrature_count, 3, 3))
    sampled_dipole = np.empty((64, quadrature_count, quadrature_count, 3))
    for j in range(64):
        for a, qa in enumerate(q[0]):
            for c, qc in enumerate(q[1]):
                displacement = np.array((qa, qc))
                cartesian = (xyz[j].ravel()
                             + np.einsum("ia,a->i", moving[j], displacement) / mass_root
                             + 0.5 * np.einsum("iab,a,b->i", second[j],
                                               displacement, displacement) / mass_root)
                tangent = (xyz_prime[j].ravel() * mass_root
                           + np.einsum("ia,a->i", moving_prime[j], displacement)
                           + 0.5 * np.einsum("iab,a,b->i", second_prime[j],
                                             displacement, displacement))
                transverse = moving[j] + np.einsum("iab,b->ia", second[j], displacement)
                metric[j, a, c] = _rigid_free_metric(
                    cartesian.reshape(10, 3), tangent, transverse)
                potential[j, a, c] = (path_potential[j]
                                      + residual_zpe[j] - residual_zpe[0]
                                      + 0.5 * displacement @ stiffness[j] @ displacement
                                      * CM_PER_HARTREE)
                sampled_dipole[j, a, c] = dipoles[j] + dipole_prime[j] @ displacement
    results = {}
    for count in grid_counts:
        if 64 % count:
            raise ValueError("torsion grid must divide the 64-point cache")
        stride = 64 // count
        solved = solve_torsion_two_bath(
            potential[::stride], metric[::stride],
            oscillator_frequencies_cm=tuple(frequencies),
            quadrature_count=quadrature_count, occupation_count=occupation_count,
            dipole_au=sampled_dipole[::stride], level_count=6,
        )
        results[str(count)] = {
            "first_gap_cm": float(solved.energies_cm[1] - solved.energies_cm[0]),
            "first_ir_km_mol": float(solved.ir_intensities_km_mol[1]),
            "relative_energies_cm": (solved.energies_cm - solved.energies_cm[0]).tolist(),
            "overlap_condition": solved.overlap_condition,
        }
    report = {
        "schema": "trinity.glycine_torsion_two_bath_moving.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02 on ORACLE",
        "selected_local_bath_indices_zero_based": [2, 3],
        "frequency_order_crossings": crossing_count,
        "reference_frequencies_cm": frequencies.tolist(),
        "solver_settings": {
            "torsion_grid_points": list(grid_counts),
            "bath_occupation_count_each": occupation_count,
            "gauss_hermite_points_each": quadrature_count,
        },
        "maximum_zpe_partition_error_cm": max(zpe_error),
        "gauge": gauge,
        "grid_results": results,
        "model_limit": ("two moving constrained harmonic channels and 21 local-ZPE "
                        "spectators; their kinetic and off-diagonal potential couplings "
                        "are not yet included, nor is the full dipole surface"),
    }
    if output is not None:
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--occupations", type=int, default=3)
    parser.add_argument("--quadrature", type=int, default=8)
    options = parser.parse_args()
    print(json.dumps(run(data_root=options.data_root, output=options.output,
                         occupation_count=options.occupations,
                         quadrature_count=options.quadrature), indent=2))
