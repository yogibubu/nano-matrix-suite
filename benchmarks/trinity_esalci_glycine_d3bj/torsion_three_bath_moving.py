"""Cache-only glycine torsion with constrained moving bath modes 0, 2, 3."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.torsional_bath import constrained_bath_frame, solve_torsion_three_bath
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import _torsion_definition
from benchmarks.trinity_esalci_glycine_d3bj.torsion_one_bath_constrained import (
    _rigid_free_metric, _scan_arrays,
)
from benchmarks.trinity_esalci_glycine_d3bj.torsion_two_bath_moving import periodic_transport


def run(*, data_root: Path = ROOT, output: Path | None = None,
        grid_counts: tuple[int, ...] = (32, 64), occupation_count: int = 2,
        quadrature_count: int = 6) -> dict:
    """Evaluate the three-channel projected spectrum from saved ORACLE tensors."""
    data_root = Path(data_root)
    xyz, gradients, hessians, dipoles, dipole_jacobians = _scan_arrays(data_root)
    path_potential = np.asarray(json.loads(
        (data_root / "torsion_dvr_relaxed.json").read_text())["potential_cm"], dtype=float)
    mass_root = np.repeat(np.sqrt(MASSES), 3)
    b_vectors = np.empty((64, 30))
    bprime = np.empty((64, 30, 30))
    lagrangian_hessians = np.empty((64, 30, 30))
    local = np.empty((64, 30, 3))
    residual_zpe = np.empty(64)
    full_zpe = np.empty(64)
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
        b_vectors[j] = b
        bprime[j] = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        lagrangian_hessians[j] = (
            hessians[j] - (gradients[j] @ b / (b @ b)) * bprime[j])
        frame = constrained_bath_frame(xyz[j], MASSES, b)
        cartesian = frame.basis / mass_root[:, None]
        eigenvalues, eigenvectors = np.linalg.eigh(
            cartesian.T @ lagrangian_hessians[j] @ cartesian)
        if eigenvalues[0] <= 0:
            raise ValueError(f"unstable constrained bath at point {j}")
        local[j] = frame.basis @ eigenvectors[:, [0, 2, 3]]
        full_zpe[j] = 0.5 * np.sqrt(eigenvalues).sum() * HESSIAN_EIGENVALUE_TO_CM
        residual_zpe[j] = (0.5 * np.sqrt(np.delete(eigenvalues, [0, 2, 3])).sum()
                           * HESSIAN_EIGENVALUE_TO_CM)
    pair, pair_gauge = periodic_transport(local[:, :, 1:3])
    first = local[:, :, 0].copy()
    for j in range(1, 64):
        if first[j - 1] @ first[j] < 0:
            first[j] *= -1
    closing = float(first[-1] @ first[0])
    if closing < 0:
        raise ValueError("the first selected bath mode has antiperiodic gauge")
    moving = np.concatenate((first[:, :, None], pair), axis=2)
    second = np.empty((64, 30, 3, 3))
    stiffness = np.empty((64, 3, 3))
    dipole_prime = np.empty((64, 3, 3))
    zpe_error = []
    for j in range(64):
        u = moving[j] / mass_root[:, None]
        stiffness[j] = u.T @ lagrangian_hessians[j] @ u
        eigenvalues = np.linalg.eigvalsh(stiffness[j])
        zpe_error.append(abs(residual_zpe[j]
                             + 0.5 * np.sqrt(eigenvalues).sum()
                             * HESSIAN_EIGENVALUE_TO_CM - full_zpe[j]))
        dipole_prime[j] = dipole_jacobians[j] @ u
        normal = b_vectors[j] / mass_root**2
        denominator = b_vectors[j] @ normal
        for a in range(3):
            for c in range(3):
                second[j, :, a, c] = (
                    -(u[:, a] @ bprime[j] @ u[:, c])
                    / denominator * normal * mass_root)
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
    q_grids = [nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
               for omega in frequencies]
    shape = (64,) + (quadrature_count,) * 3
    potential = np.empty(shape)
    metric = np.empty(shape + (4, 4))
    sampled_dipole = np.empty(shape + (3,))
    for j in range(64):
        for indices in product(range(quadrature_count), repeat=3):
            q = np.array([q_grids[a][index] for a, index in enumerate(indices)])
            cartesian = (xyz[j].ravel()
                         + np.einsum("ia,a->i", moving[j], q) / mass_root
                         + 0.5 * np.einsum("iab,a,b->i", second[j], q, q) / mass_root)
            tangent = (xyz_prime[j].ravel() * mass_root
                       + np.einsum("ia,a->i", moving_prime[j], q)
                       + 0.5 * np.einsum("iab,a,b->i", second_prime[j], q, q))
            transverse = moving[j] + np.einsum("iab,b->ia", second[j], q)
            key = (j,) + indices
            metric[key] = _rigid_free_metric(
                cartesian.reshape(10, 3), tangent, transverse)
            potential[key] = (path_potential[j]
                              + residual_zpe[j] - residual_zpe[0]
                              + 0.5 * q @ stiffness[j] @ q * CM_PER_HARTREE)
            sampled_dipole[key] = dipoles[j] + dipole_prime[j] @ q
    results = {}
    for count in grid_counts:
        if 64 % count == 0:
            stride = 64 // count
            sampled_potential = potential[::stride]
            sampled_metric = metric[::stride]
            sampled_mu = sampled_dipole[::stride]
        elif count % 64 == 0:
            sampled_potential = resample(potential, count, axis=0)
            sampled_metric = resample(metric, count, axis=0)
            sampled_mu = resample(sampled_dipole, count, axis=0)
        else:
            raise ValueError("torsion grid must divide or extend the 64-point cache")
        solved = solve_torsion_three_bath(
            sampled_potential, sampled_metric,
            oscillator_frequencies_cm=tuple(frequencies),
            quadrature_count=quadrature_count, occupation_count=occupation_count,
            dipole_au=sampled_mu, level_count=6,
        )
        results[str(count)] = {
            "first_gap_cm": float(solved.energies_cm[1] - solved.energies_cm[0]),
            "first_ir_km_mol": float(solved.ir_intensities_km_mol[1]),
            "relative_energies_cm": (solved.energies_cm - solved.energies_cm[0]).tolist(),
            "overlap_condition": solved.overlap_condition,
        }
    report = {
        "schema": "trinity.glycine_torsion_three_bath_moving.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02 on ORACLE",
        "selected_local_bath_indices_zero_based": [0, 2, 3],
        "reference_frequencies_cm": frequencies.tolist(),
        "minimum_first_channel_seam_overlap": closing,
        "pair_gauge": pair_gauge,
        "maximum_zpe_partition_error_cm": max(zpe_error),
        "solver_settings": {
            "torsion_grid_points": list(grid_counts),
            "grid_points_above_64_from_periodic_fourier_interpolation": [
                count for count in grid_counts if count > 64],
            "bath_occupation_count_each": occupation_count,
            "gauss_hermite_points_each": quadrature_count,
        },
        "grid_results": results,
        "model_limit": ("three moving harmonic channels and 20 local-ZPE spectators; "
                        "kinetic and potential couplings to spectator excitations and "
                        "higher dipole derivatives are omitted"),
    }
    if output is not None:
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--occupations", type=int, default=2)
    parser.add_argument("--quadrature", type=int, default=6)
    options = parser.parse_args()
    print(json.dumps(run(data_root=options.data_root, output=options.output,
                         occupation_count=options.occupations,
                         quadrature_count=options.quadrature), indent=2))
